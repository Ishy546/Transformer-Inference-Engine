#!/usr/bin/env bash
# Configure + build + run C++ tests (Linux / WSL). Usage: ./build.sh [cmake args...]
set -euo pipefail
cd "$(dirname "$0")"
CMAKE="${CMAKE:-cmake}"
"$CMAKE" -S . -B build -DCMAKE_BUILD_TYPE=Release "$@"
"$CMAKE" --build build -j"$(nproc)"
(cd build && ./test_engine)
