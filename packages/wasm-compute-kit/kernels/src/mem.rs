//! Linear-memory allocation for the TS `Heap` (std's allocator: dlmalloc on wasm32).

use std::alloc::{alloc, dealloc, Layout};

/// Allocate `size` bytes aligned to `align` (a power of two); 0 on failure.
#[no_mangle]
pub extern "C" fn wck_alloc(size: usize, align: usize) -> *mut u8 {
    match Layout::from_size_align(size.max(1), align.max(1)) {
        Ok(l) => unsafe { alloc(l) },
        Err(_) => std::ptr::null_mut(),
    }
}

/// Free a block from `wck_alloc` (same size and align).
#[no_mangle]
pub extern "C" fn wck_free(ptr: *mut u8, size: usize, align: usize) {
    if ptr.is_null() {
        return;
    }
    if let Ok(l) = Layout::from_size_align(size.max(1), align.max(1)) {
        unsafe { dealloc(ptr, l) }
    }
}

/// ABI version: bumped whenever an export's signature or semantics change, so a
/// stale embedded binary is caught at load instead of misbehaving.
#[no_mangle]
pub extern "C" fn wck_abi() -> u32 {
    12
}
