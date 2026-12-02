#!/usr/bin/env bash
# Run from an Ascend environment with TileLang, torch_npu, and pytest installed.
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
baseline=49a51226eb4068d5c0bf205cee886d2a7dcf0b05
scratch="$(mktemp -d)"
trap 'rm -rf -- "$scratch"' EXIT

git init -q "$scratch/tilelang"
git -C "$scratch/tilelang" fetch --depth=1 https://github.com/tile-ai/tilelang.git "$baseline"
git -C "$scratch/tilelang" checkout -q --detach FETCH_HEAD
examples="$scratch/tilelang/examples/ascend/flash_attention"

run_mha() {
    printf '\n=== %s ===\n' "$1"
    # Use the installed TileLang without the checkout's pytest hooks.
    python -m pytest -q --noconftest "$examples/test_mha.py"
    python "$examples/example_mha.py"
}

run_mha "PR #3896 baseline"
cp -- "$repo_dir/core.py" "$repo_dir/example_mha.py" "$examples/"
rm -rf -- "$examples/__pycache__"
run_mha "Q4-MHA optimized"
