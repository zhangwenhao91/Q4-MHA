"""Isolate the Ascend MHA pipeline settings that trigger AIVE at 128 x 128."""

import argparse
import itertools
import json
import os
import re
import shutil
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


def add_source_dump(source, capture_binary=False, legacy_device_link=False):
    if "from pathlib import Path\n" not in source:
        source = replace_once(source, "import sys\n", "import sys\nfrom pathlib import Path\n")
    if capture_binary:
        forward = "        forward = tilelang.compile(program, out_idx=None if split else -1, pass_configs=pass_configs)\n"
        source = replace_once(source, forward, """        from unittest.mock import patch
        from tilelang.contrib import bisheng

        compile_ascend = bisheng.compile_ascend
        output = Path(__file__).parent

        def capture_ascend(code, *args, **kwargs):
            binary = compile_ascend(code, *args, **kwargs)
            (output / "device-input.asc").write_text(code, encoding="utf-8")
            (output / "kernel.aibin").write_bytes(binary)
            return binary

        with patch.object(bisheng, "compile_ascend", capture_ascend):
            forward = tilelang.compile(program, out_idx=None if split else -1, pass_configs=pass_configs)
        if not (output / "kernel.aibin").is_file():
            pytest.fail("Bisheng did not return a device binary through the Ascend compile callback")
""")
    if legacy_device_link:
        source = replace_once(
            source, '            (output / "kernel.aibin").write_bytes(binary)\n',
            """            import subprocess

            if binary[:6] != b"\\x7fELF\\x02\\x01" or binary[16:18] != b"\\x01\\x00":
                raise RuntimeError("Expected Bisheng to return a little-endian ELF64 ET_REL")
            relocatable = output / "kernel.rel.o"
            executable = output / "kernel.aibin"
            relocatable.write_bytes(binary)
            subprocess.run(
                [os.environ["Q4_MHA_DEVICE_LINKER"], "-m", "aicorelinux", "-Ttext", "0",
                 "--no-mmap-output-file", str(relocatable), "-o", str(executable)],
                check=True,
            )
            binary = bytearray(executable.read_bytes())
            if binary[:6] != b"\\x7fELF\\x02\\x01" or binary[16:18] != b"\\x02\\x00":
                raise RuntimeError("Expected device linker to return a little-endian ELF64 ET_EXEC")
            print("[probe] linked Bisheng ET_REL to ET_EXEC before runtime load", flush=True)
""",
        )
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
    parser.add_argument("--pc-probe", action="store_true",
                        help="Run only the offset A/B and save device binaries and a fault core dump")
    parser.add_argument("--no-jump-tables", action="store_true",
                        help="Pass -fno-jump-tables to Bisheng in the offset A/B")
    parser.add_argument("--legacy-device-link", type=Path, metavar="LD_LLD",
                        help="Link Bisheng's ET_REL with the supplied CANN ld.lld before runtime load")
    args = parser.parse_args()
    if args.no_jump_tables and not args.pc_probe:
        parser.error("--no-jump-tables requires --pc-probe")
    if args.legacy_device_link is not None and (not args.pc_probe or args.no_jump_tables):
        parser.error("--legacy-device-link requires --pc-probe and jump tables enabled")

    two_stage = read_source(args.repo, TWO_STAGE)
    three_stage = read_source(args.repo, THREE_STAGE)
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, TILELANG_DISABLE_CACHE="1", PYTHONUNBUFFERED="1")
    if args.legacy_device_link is not None:
        # Preserve the ld.lld argv[0] name when CANN provides it as a symlink to lld.
        env["Q4_MHA_DEVICE_LINKER"] = os.path.abspath(args.legacy_device_link)
    objdump = shutil.which("msobjdump") if args.pc_probe else None
    results = []
    for label, revision, source in variants(two_stage, three_stage):
        if args.pc_probe and label not in (
            "2stage-offset1-buffers2-qversion0", "2stage-offset0-buffers2-qversion0",
        ):
            continue
        directory = output / label
        directory.mkdir()
        source = add_source_dump(
            source, capture_binary=args.pc_probe, legacy_device_link=args.legacy_device_link is not None,
        )
        if args.no_jump_tables:
            anchor = "    pass_configs = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}\n"
            source = replace_once(
                source, anchor,
                anchor + '    pass_configs[tilelang.PassConfigKey.TL_DEVICE_COMPILE_FLAGS] = ["-fno-jump-tables"]\n',
            )
        test_file = directory / "test_mha.py"
        compile(source, str(test_file), "exec")
        test_file.write_text(source, encoding="utf-8")
        if args.prepare_only:
            continue

        log_path = directory / "pytest.log"
        run_env = env
        if args.pc_probe and "offset1" in label:
            dump_dir = directory / "core-dump"
            dump_dir.mkdir()
            run_env = dict(env, ASCEND_DUMP_SCENE="aic_err_detail_dump", ASCEND_DUMP_PATH=str(dump_dir))
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                [sys.executable, "-m", "pytest", "--noconftest", "-sv", CASE],
                cwd=directory, env=run_env, stdout=log, stderr=subprocess.STDOUT,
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
            "no_jump_tables": args.no_jump_tables,
            "legacy_device_link": args.legacy_device_link is not None,
            "generated_source": (directory / "generated.asc").exists(),
        }
        if args.pc_probe:
            binary = directory / "kernel.aibin"
            result["device_binary"] = binary.is_file()
            result["aiv_pc_offsets"] = sorted({
                hex(int(current, 16) - int(start, 16))
                for start, current in re.findall(
                    r"aivec error[^\n]*pc start: (0x[0-9a-fA-F]+), current: (0x[0-9a-fA-F]+)", log,
                )
            })
            result["core_dumps"] = [str(p) for p in directory.rglob("*.core")]
            if objdump and binary.is_file():
                for flag, name in (("--sass", "kernel.sass"), ("--dump-elf", "kernel.elf.txt")):
                    with (directory / name).open("w", encoding="utf-8") as stream:
                        dump = subprocess.run(
                            [objdump, flag, str(binary)], stdout=stream, stderr=subprocess.STDOUT,
                        )
                    result[name + "_returncode"] = dump.returncode
        results.append(result)
        print(json.dumps(result), flush=True)
        (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
