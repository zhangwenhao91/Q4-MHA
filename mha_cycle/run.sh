#!/usr/bin/env bash
set -euo pipefail

src="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cann="${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:?Source the CANN toolkit set_env.sh first}}"
cann_target="$cann/$(uname -m)-linux"
build="$(mktemp -d)"
trap 'rm -rf -- "$build"' EXIT
stage="${1:-}"

for variant in qkt kqt; do
    if [[ -n "$stage" ]]; then
        python3 "$src/instrument.py" "$src/$variant.h" "$stage" "$build/kernel.h"
    else
        cp "$src/$variant.h" "$build/kernel.h"
    fi
    bisheng -O2 -g -std=c++20 --npu-arch=dav-3510 \
        -I"$build" -I"$src" -I"$src/../softmax_cycle" -I"$cann_target/include" \
        -L"$cann_target/lib64" "$src/run.asc" -lascendcl -o "$build/$variant"
done

for variant in qkt kqt; do
    printf '\n%s\n' "$variant"
    "$build/$variant" | tee "$build/$variant.log"
done

python3 - "$build" "$stage" <<'PY'
import re
import sys
from pathlib import Path
from statistics import median

medians = {}
stage = sys.argv[2]
for variant in ("qkt", "kqt"):
    log = (Path(sys.argv[1]) / f"{variant}.log").read_text()
    rows = [tuple(map(int, row)) for row in re.findall(r"^cycles=(\d+),(\d+),(\d+)$", log, re.M)]
    if len(rows) != 32 or any(min(row) <= 0 for row in rows):
        raise SystemExit(f"{variant}: expected 32 rows of positive cycle samples")
    medians[variant] = median(map(max, rows))
    for label, samples in zip(("AIC", "AIV0", "AIV1"), zip(*rows)):
        if stage and all(value == 1 for value in samples):
            continue
        print(f"{variant} {label}: median={median(samples):g}, range={min(samples)}-{max(samples)} cycles")
    print(f"{variant} {stage or 'block'} (max of subcores per launch): median={medians[variant]:g} cycles")
print(f"{stage or 'Block'} speedup: {medians['qkt'] / medians['kqt']:.4f}x")
PY
