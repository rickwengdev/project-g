#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ "$(uname -sm)" != "Darwin arm64" ]; then
    echo "The native backend requires Apple Silicon macOS. Existing ONNX modes remain available." >&2
    exit 1
fi
mkdir -p .native
clang++ -O3 -std=c++17 -mcpu=native -Wall -Wextra -dynamiclib -framework Accelerate kernels.cpp -o ".native/temp-$$.dylib"
mv ".native/temp-$$.dylib" .native/libproject_g.dylib
