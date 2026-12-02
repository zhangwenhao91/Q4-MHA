#!/usr/bin/env bash
# Requires an Ascend 950 environment with TileLang, torch_npu, msprof and ops-transformer.
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ref=896bb5f9502c9b73ee95ab626ae28eba057b6b3d
scratch="$(mktemp -d)"
trap 'rm -rf -- "$scratch"' EXIT

git init -q "$scratch"
git -C "$scratch" fetch --depth=1 https://gitcode.com/leonardzzZ/tilelang-op-tests.git "$ref"
git -C "$scratch" checkout -q --detach FETCH_HEAD

cd "$scratch"
PERF_ASSERT_FASTER="${PERF_ASSERT_FASTER:-0}" PERF_ROUNDS="${PERF_ROUNDS:-3}" MHA_FA_BASELINE=1 \
    python - "$repo_dir" "$@" <<'PY'
import sys
from pathlib import Path

import pytest

sys.path[:0] = [sys.argv[1], str(Path("mha").resolve())]

from example_mha import compile_mha
import test_mha


def build_optimized_kernel(cfg, q_len, kv_len):
    if cfg.get("dynamic"):
        return compile_mha()
    return compile_mha(q_len, kv_len, num_blocks=cfg.get("num_blocks"))


class RequireMeasurements:
    def pytest_sessionfinish(self, session, exitstatus):
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if exitstatus == pytest.ExitCode.OK and reporter.stats.get("skipped"):
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


test_mha.build_mha_kernel = build_optimized_kernel
raise SystemExit(pytest.main(
    ["--noconftest", "-v", "-s", "-rs", "mha/test_mha_baseline.py", *sys.argv[2:]],
    plugins=[RequireMeasurements()],
))
PY
