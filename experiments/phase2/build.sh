#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
mkdir -p .native
case "$(uname -s)" in
Darwin) lib=.native/libpacked.dylib; flags='-dynamiclib -mcpu=native' ;;
Linux) lib=.native/libpacked.so; flags='-shared -march=native' ;;
*) echo 'Only macOS and Linux are supported by this build script' >&2; exit 1 ;;
esac
"${CXX:-c++}" -O3 -std=c++17 -Wall -Wextra -fPIC $flags experiments/phase2/packed.cpp -o "$lib.$$"
mv "$lib.$$" "$lib"
