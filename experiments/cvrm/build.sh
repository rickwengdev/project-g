#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
mkdir -p .native
case "$(uname -s)" in
    Darwin) target=.native/libcvrm.dylib; flag=-dynamiclib ;;
    Linux) target=.native/libcvrm.so; flag=-shared ;;
    *) echo 'Build requires macOS or Linux' >&2; exit 1 ;;
esac
"${CXX:-c++}" -O3 -std=c++17 -fPIC -Wall -Wextra "$flag" experiments/cvrm/kernel.cpp -o "$target.$$"
mv "$target.$$" "$target"
