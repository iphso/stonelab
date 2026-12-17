#!/usr/bin/env bash
# Run cargo on the ik crate in the kit's Rust image without a compose network (the crate has no
# dependencies, so it builds offline):  scripts/ik-cargo.sh test --release
#                                       scripts/ik-cargo.sh run --release --example bench
# Native builds go to target/ik-native, wasm (--target wasm32-unknown-unknown) to target/ik.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p target .cargo-home
IMAGE=${IK_IMAGE:-wasm-compute-kit-build-wasm}
TD=target/ik-native; RF=""
for a in "$@"; do [[ "$a" == wasm32-unknown-unknown ]] && { TD=target/ik; RF="-C target-feature=+simd128"; }; done
exec docker run --rm --network none -u "$(id -u):$(id -g)" -v "$PWD/ik:/workspace/ik" -v "$PWD/target:/workspace/target" \
  -v "$PWD/.cargo-home:/workspace/.cargo-home" -e CARGO_HOME=/workspace/.cargo-home -e CARGO_TARGET_DIR=/workspace/$TD \
  -e RUSTFLAGS="$RF" -w /workspace "$IMAGE" cargo "$1" --manifest-path ik/Cargo.toml "${@:2}"
