#!/usr/bin/env bash
set -euo pipefail

src="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
tilelang_src="${1:?Usage: bash softmax_cycle/run.sh /path/to/tilelang}"
cann="${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:?Source the CANN toolkit set_env.sh first}}"
cann_target="$cann/$(uname -m)-linux"
build="$(mktemp -d)"
trap 'rm -rf -- "$build"' EXIT

for variant in qkt kqt; do
    cp "$src/$variant.h" "$build/softmax-vf.h"
    bisheng -O2 -g -std=c++20 --npu-arch=dav-3510 \
        -I"$build" -I"$tilelang_src/src" -I"$cann_target/include" \
        -L"$cann_target/lib64" "$src/softmax-cycle.asc" -lascendcl -o "$build/$variant"
done

for variant in qkt kqt; do
    printf '\n%s\n' "$variant"
    "$build/$variant" | tee "$build/$variant.log"
done

python3 - "$build" <<'PY'
import re
import sys
from pathlib import Path
from statistics import median

build = Path(sys.argv[1])
medians = {}
for variant in ("qkt", "kqt"):
    log = (build / f"{variant}.log").read_text()
    samples = [int(value) for value in re.findall(r"^softmax_cycles=(\d+)$", log, re.M)]
    if len(samples) != 32 or min(samples) <= 0:
        raise SystemExit(f"{variant}: expected 32 positive cycle samples")
    medians[variant] = median(samples)
    print(f"{variant}: median={medians[variant]:g}, range={min(samples)}–{max(samples)} cycles")
print(f"KQt speedup: {medians['qkt'] / medians['kqt']:.4f}x")
print(f"KQt cycle reduction: {1 - medians['kqt'] / medians['qkt']:.2%}")
PY
