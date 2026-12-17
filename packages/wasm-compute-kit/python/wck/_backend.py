"""The kernels behind one calling convention, two ways:

- native CPython: kernels/ built as a shared library (scripts/build.sh ->
  python/wck/libwck_kernels.so), called through ctypes. Pointers are real
  addresses, so arrays are passed in place.
- Pyodide (sys.platform == "emscripten"): the same kernels.wasm the TS side
  embeds, instantiated as its own WebAssembly instance. Pointers are offsets in
  that instance's memory; arrays are copied in and out around each call.
- CPython without the native library: that same checked-in kernels.wasm, run by
  wasmtime (a pip wheel on every platform), so a fresh clone needs no Rust or
  Docker. Same copy-in/out convention as Pyodide; one thread.

Same Rust source, same arithmetic (the bitwise contract in the README), so
both give the same bits.

Calls take ints, floats and numpy arrays; In(a) copies a in (wasm) and
InOut(a) copies it back after the call. Natively both just pass a's address.

map(name, argsets) runs independent calls side by side: native threads
(ctypes releases the GIL; WCK_THREADS of them, default 1 so a sweep that runs a
design per core does not oversubscribe), or under Pyodide the page's worker
pool (pyworker.js `wckPool`, which needs a cross-origin isolated page for its
SharedArrayBuffer) -- else one after another. Callers split work into a fixed
number of chunks and combine the chunks in order, so the result does not
depend on how many threads ran them.
"""
import ctypes
import os
import sys
from pathlib import Path

import numpy as np

ABI = 12

# name: (argument kinds, result kind). z = usize, p = pointer, u = u32, i = i32, d = f64
SIG = {
    "wck_abi": ("", "u"),
    "wck_gl_new": ("zppppzzuz", "p"),
    "wck_gl_free": ("p", None),
    "wck_gl_factor": ("ppd", "i"),
    "wck_gl_solve": ("pp", "u"),
    "wck_gl_n": ("p", "z"),
    "wck_gl_nnz": ("p", "z"),
    "wck_gl_fronts": ("p", "z"),
    "wck_gl_flops": ("p", "d"),
    "wck_gl_factor_size": ("p", "z"),
    "wck_gl_fail_col": ("p", "i"),
    "wck_gl_sep": ("p", "z"),
    "wck_gl_set_threads": ("pz", None),
    "wck_ep_track": ("zzppppupuzpppuuzzpppppppppp", "u"),
    "wck_ep_track_inertial": ("zzppppupuzppppuuzzpppppppppppp", "u"),
    "wck_ep_charge": ("zppppdddpp", None),
    "wck_st_trace": ("zzpppppppuuzzpppppppppzpppp", "z"),
}


class In:
    def __init__(self, a):
        self.a = np.ascontiguousarray(a)


class InOut(In):
    def __init__(self, a):
        if not (a.flags.c_contiguous and a.flags.writeable):
            raise ValueError("InOut needs a writeable contiguous array")
        self.a = a


_CT = {"z": ctypes.c_size_t, "p": ctypes.c_void_p, "u": ctypes.c_uint32, "i": ctypes.c_int32, "d": ctypes.c_double}


class Native:
    kind = "native"

    def __init__(self, path):
        self.lib = ctypes.CDLL(str(path))
        for name, (args, res) in SIG.items():
            f = getattr(self.lib, name)
            f.argtypes = [_CT[c] for c in args]
            f.restype = _CT[res] if res else None
        self.path = path

    @property
    def threads(self):
        return max(1, int(os.environ.get("WCK_THREADS", "1")))

    def map(self, name, argsets):
        argsets = list(argsets)
        if self.threads <= 1 or len(argsets) <= 1:
            return [self.call(name, *a) for a in argsets]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(min(self.threads, len(argsets))) as ex:
            return list(ex.map(lambda a: self.call(name, *a), argsets))

    def call(self, name, *args):
        keep = [a.a if isinstance(a, In) else a for a in args]
        conv = [a.ctypes.data if isinstance(a, np.ndarray) else a for a in keep]
        return getattr(self.lib, name)(*conv)


class Wasm:
    kind = "wasm"

    def __init__(self, wasm_bytes):
        import js
        from pyodide.ffi import to_js
        mod = js.WebAssembly.Module.new(to_js(wasm_bytes))
        self.inst = js.WebAssembly.Instance.new(mod, js.Object.new())
        self.ex = self.inst.exports
        self.js = js

    @property
    def pool(self):
        """The page's worker pool (pyworker.js), if it is up."""
        p = getattr(self.js, "wckPool", None)
        return p if p is not None and bool(getattr(p, "ready", False)) else None

    @property
    def threads(self):
        p = self.pool
        return int(p.size) if p is not None else 1

    _TYPED = {np.dtype(np.float64): "Float64Array", np.dtype(np.int32): "Int32Array", np.dtype(np.uint32): "Uint32Array"}

    def map(self, name, argsets):
        """Calls side by side on the pool's workers (each with its own kernel instance)."""
        argsets = list(argsets)
        pool = self.pool
        if pool is None or len(argsets) <= 1:
            return [self.call(name, *a) for a in argsets]
        from pyodide.ffi import to_js
        js = self.js
        jobs = js.Array.new()
        for args in argsets:
            spec = js.Array.new()
            for a in args:
                if isinstance(a, In):
                    T = getattr(js, self._TYPED[a.a.dtype])
                    arr = T.new(a.a.size)
                    if a.a.size:
                        arr.assign(a.a.ravel())
                    spec.push(to_js({"a": arr, "out": isinstance(a, InOut)}, dict_converter=js.Object.fromEntries))
                else:
                    spec.push(to_js({"n": a}, dict_converter=js.Object.fromEntries))
            jobs.push(spec)
        res = pool.run(name, jobs)            # blocks this worker until every job is done
        rets = []
        for j, args in enumerate(argsets):
            outs = res.outs[j]
            k = 0
            for a in args:
                if isinstance(a, InOut):
                    if a.a.size:
                        outs[k].assign_to(a.a.reshape(-1))
                    k += 1
            r = res.rets[j]
            if SIG[name][1] in ("p", "z"):
                r = int(r) & 0xFFFFFFFF
            rets.append(r)
        return rets

    def heap_bytes(self):
        """Size of the kernels' linear memory (it only grows)."""
        return int(self.ex.memory.buffer.byteLength)

    def _bytes(self, ptr, n):
        return self.js.Uint8Array.new(self.ex.memory.buffer, ptr, n)

    def call(self, name, *args):
        ex, staged, conv = self.ex, [], []
        try:
            for a in args:
                if isinstance(a, In):
                    nb = max(a.a.nbytes, 8)
                    p = ex.wck_alloc(nb, 16) & 0xFFFFFFFF
                    if not p:
                        raise MemoryError(f"wck: wasm alloc of {nb} bytes")
                    if a.a.nbytes:
                        self._bytes(p, a.a.nbytes).assign(memoryview(a.a).cast("B"))
                    staged.append((p, nb, a))
                    conv.append(p)
                else:
                    conv.append(a)
            r = getattr(ex, name)(*conv)
            if SIG[name][1] in ("p", "z"):
                r = int(r) & 0xFFFFFFFF       # wasm32 returns i32: a pointer or size past 2 GB comes back negative
            for p, nb, a in staged:
                if isinstance(a, InOut) and a.a.nbytes:
                    self._bytes(p, a.a.nbytes).assign_to(memoryview(a.a).cast("B"))
            return r
        finally:
            for p, nb, _ in staged:
                ex.wck_free(p, nb, 16)


class Wasmtime:
    """The checked-in kernels.wasm under CPython, through wasmtime."""
    kind = "wasm"
    threads = 1

    def __init__(self, wasm_bytes):
        import wasmtime
        self._wt = wasmtime
        self.store = wasmtime.Store(wasmtime.Engine())
        inst = wasmtime.Instance(self.store, wasmtime.Module(self.store.engine, wasm_bytes), [])
        ex = inst.exports(self.store)
        self.mem = ex["memory"]
        self.fns = {}
        for name in list(SIG) + ["wck_alloc", "wck_free"]:
            f = ex[name]
            self.fns[name] = (f, [str(t) for t in f.type(self.store).params])
        import atexit
        atexit.register(self._close)      # drop wasmtime objects before interpreter teardown (its finalizers need the module)

    def _close(self):
        self.fns.clear()
        self.mem = self.store = None

    def map(self, name, argsets):
        return [self.call(name, *a) for a in argsets]

    def heap_bytes(self):
        return int(self.mem.data_len(self.store))

    def _f(self, name, *args):
        f, types = self.fns[name]
        conv = []
        for a, t in zip(args, types):
            if t == "f64" or t == "f32":
                conv.append(float(a))
            else:
                a = int(a) & 0xFFFFFFFF if t == "i32" else int(a)
                conv.append(a - (1 << 32) if t == "i32" and a >= 1 << 31 else a)
        return f(self.store, *conv)

    def _base(self):
        return ctypes.addressof(self.mem.data_ptr(self.store).contents)

    def call(self, name, *args):
        staged, conv = [], []
        try:
            for a in args:
                if isinstance(a, In):
                    nb = max(a.a.nbytes, 8)
                    p = self._f("wck_alloc", nb, 16) & 0xFFFFFFFF
                    if not p:
                        raise MemoryError(f"wck: wasm alloc of {nb} bytes")
                    if a.a.nbytes:
                        ctypes.memmove(self._base() + p, a.a.ctypes.data, a.a.nbytes)
                    staged.append((p, nb, a))
                    conv.append(p)
                else:
                    conv.append(a)
            r = self._f(name, *conv)
            if SIG[name][1] in ("p", "z", "u"):
                r = int(r) & 0xFFFFFFFF       # wasm32 returns i32: a pointer or size past 2 GB comes back negative
            base = self._base()               # memory may have grown during the call
            for p, nb, a in staged:
                if isinstance(a, InOut) and a.a.nbytes:
                    ctypes.memmove(a.a.ctypes.data, base + p, a.a.nbytes)
            return r
        finally:
            for p, nb, _ in staged:
                self._f("wck_free", p, nb, 16)


def _wasm_bytes():
    import base64
    from ._kernels_wasm import KERNELS_WASM_BASE64
    return base64.b64decode(KERNELS_WASM_BASE64)


def _native_path():
    here = Path(__file__).resolve().parent
    cands = [os.environ.get("WCK_LIB"), here / "libwck_kernels.so",
             here.parents[1] / "target" / "native" / "release" / "libwck_kernels.so"]
    for c in cands:
        if c and Path(c).is_file():
            return Path(c)
    return None


def load():
    """Native kernels if built (or WCK_LIB), else the checked-in wasm: Pyodide's own
    WebAssembly, or wasmtime under CPython. WCK_BACKEND=wasm forces the wasm."""
    if sys.platform == "emscripten":
        b = Wasm(_wasm_bytes())
    else:
        path = None if os.environ.get("WCK_BACKEND") == "wasm" else _native_path()
        b = Native(path) if path else Wasmtime(_wasm_bytes())
    abi = b.call("wck_abi")
    if abi != ABI:
        raise ImportError(f"wck: kernel ABI {abi}, binding expects {ABI} (rebuild: scripts/build.sh)")
    return b
