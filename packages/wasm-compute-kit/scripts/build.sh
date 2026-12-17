#!/usr/bin/env bash
# Build the Rust kernels to wasm32 + simd128 (in Docker) and embed the binary as
# src/kernels.wasm.ts (base64), so consumers get it with a plain import: no
# fetch, no bundler wasm plugin, works inlined into a single-file worker.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p target .cargo-home
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose run --rm build-wasm
node scripts/embed.mjs target/wasm32-unknown-unknown/release/wck_kernels.wasm src/kernels.wasm.ts
# the same kernels for CPython: native .so (ctypes), and the wasm for Pyodide as a module
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose run --rm build-native
# install by rename: processes that have the old library mapped keep a valid file
cp target/native/release/libwck_kernels.so python/wck/.libwck_kernels.so.tmp && mv -f python/wck/.libwck_kernels.so.tmp python/wck/libwck_kernels.so
node scripts/embed.mjs target/wasm32-unknown-unknown/release/wck_kernels.wasm python/wck/_kernels_wasm.py
