#!/bin/sh
# Build tomorin.wasm. Needs the Rust target wasm32-unknown-unknown and `npm install` for wasm-opt.
set -e
cd "$(dirname "$0")"
# Panic messages name source files. Keep the home folder out of a file that others download.
RUSTFLAGS="-C target-feature=+simd128 --remap-path-prefix=$HOME=~" \
  cargo build --profile web --target wasm32-unknown-unknown
node_modules/.bin/wasm-opt -O3 --converge --strip-debug --strip-producers \
  --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext --enable-mutable-globals \
  ../target/wasm32-unknown-unknown/web/tomorin_web.wasm -o tomorin.wasm
cp ../../LICENSE ../../NOTICE . # For the package.
ls -l tomorin.wasm
