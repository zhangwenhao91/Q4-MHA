"""Isolate the Ascend MHA pipeline settings that trigger AIVE at 128 x 128."""

import argparse
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path


TWO_STAGE = "c132218c617270a224ece2769bef2319ab763f6b"
THREE_STAGE = "155ca9b26a694087020cd83afb8c561ac927f368"
CASE = "test_mha.py::test_mha_correctness[mha_static_q128-k128]"
SOURCE_PATH = "mha/test_mha.py"


def read_source(repo, revision):
    return subprocess.check_output(
        ["git", "-C", str(repo), "show", f"{revision}:{SOURCE_PATH}"],
        encoding="utf-8",
    )


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one source anchor: {old!r}")
    return source.replace(old, new, 1)


def add_source_dump(source):
    if "from pathlib import Path\n" not in source:
        source = replace_once(source, "import sys\n", "import sys\nfrom pathlib import Path\n")
    anchor = "        merge = tilelang.compile(_merge_partials(q_dim, kv_dim, cores), pass_configs=pass_configs) if split else None\n"
    return replace_once(source, anchor, anchor + """
        Path(__file__).with_name("generated.asc").write_text(
            forward.get_kernel_source(), encoding="utf-8",
        )
        print(f"[probe] source saved; tilelang={tilelang.__version__}", flush=True)
""")


def variants(two_stage, three_stage):
    for offset, buffers, q_version in itertools.product((True, False), (2, 3), (False, True)):
        label = f"2stage-offset{int(offset)}-buffers{buffers}-qversion{int(q_version)}"
        source = replace_once(
            two_stage, 'annotations={"enable_offset": True}', f'annotations={{"enable_offset": {offset}}}',
        )
        for buffer in ("K_shared", "V_shared", "S_ub"):
            source = replace_once(source, f"{buffer}: 2,", f"{buffer}: {buffers},")
        if q_version:
            source = replace_once(
                source, f"                    K_shared: {buffers},",
                f"                    qk_b_l0: 1,\n                    K_shared: {buffers},",
            )
        yield label, TWO_STAGE, source
    yield "3stage-control", THREE_STAGE, three_stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Local tilelang-op-tests Git checkout")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--prepare-only", action="store_true", help="Generate variants without running on NPU")
    args = parser.parse_args()

    two_stage = read_source(args.repo, TWO_STAGE)
    three_stage = read_source(args.repo, THREE_STAGE)
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, TILELANG_DISABLE_CACHE="1", PYTHONUNBUFFERED="1")
    results = []
    for label, revision, source in variants(two_stage, three_stage):
        directory = output / label
        directory.mkdir()
        source = add_source_dump(source)
        test_file = directory / "test_mha.py"
        compile(source, str(test_file), "exec")
        test_file.write_text(source, encoding="utf-8")
        if args.prepare_only:
            continue

        log_path = directory / "pytest.log"
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                [sys.executable, "-m", "pytest", "--noconftest", "-sv", CASE],
                cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT,
            )
        log = log_path.read_text(encoding="utf-8", errors="replace")
        if completed.returncode == 0 and "1 passed" in log:
            status = "passed"
        elif "aivec error" in log and "507015" in log:
            status = "aive_507015"
        elif "507015" in log:
            status = "device_507015"
        else:
            status = "check_log"
        result = {
            "variant": label, "source_revision": revision, "status": status,
            "returncode": completed.returncode, "log": str(log_path),
            "generated_source": (directory / "generated.asc").exists(),
        }
        results.append(result)
        print(json.dumps(result), flush=True)
        (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
