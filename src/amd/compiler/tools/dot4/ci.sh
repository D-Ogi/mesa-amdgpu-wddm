#!/bin/sh
# Copyright (c) 2026 D-Ogi
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Run from the root of the patched Mesa tree, with a new output directory.
set -eu
build=${1:-build-dot4}
mode=${2:-ndebug}
tool=src/amd/compiler/aco_dot4_count
tests=src/amd/compiler/tools/dot4
case "$mode" in
  ndebug) ndebug=true; type=plain ;;
  debug) ndebug=false; type=debug ;;
  *) echo 'expected ndebug or debug' >&2; exit 1 ;;
esac
test ! -e "$build" || { echo "need a fresh build directory: $build" >&2; exit 1; }
command -v spirv-val
meson setup "$build" . --wrap-mode=nofallback \
  -Dbuildtype="$type" -Dbuild-aco-dot4-count=true \
  -Dgallium-drivers= -Dvulkan-drivers=amd -Dllvm=disabled \
  -Dglx=disabled -Dopengl=false -Dgles1=disabled -Dgles2=disabled \
  -Dplatforms= -Degl=disabled -Dgbm=disabled -Dvideo-codecs= \
  -Dshared-glapi=disabled -Dvalgrind=disabled -Dlibunwind=disabled \
  -Dxmlconfig=disabled -Dcpp_args="-O0 -g0" -Dc_args="-O0 -g0" \
  -Db_ndebug="$ndebug" -Dbuild-tests=false
ninja -C "$build" -j "${JOBS:-4}" "$tool"
meson test -C "$build" --no-rebuild --suite aco-dot4 --print-errorlogs
python3 "$tests/run.py" "$build/$tool" --baseline "$tests/reference.csv" \
   --strict-isa --out "$build/dot4-report"
