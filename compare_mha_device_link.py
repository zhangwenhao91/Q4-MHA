"""Compare Ascend device-link paths for the same captured MHA source."""

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path


def run(command, log):
    with log.open("w", encoding="utf-8") as stream:
        stream.write(f"$ {shlex.join(map(str, command))}\n")
        stream.flush()
        return subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT).returncode


def linker_path(bisheng):
    candidates = []
    for name in ("BISHENG_HOME", "ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        if value := os.environ.get(name):
            root = Path(value)
            candidates.extend((root / "bin/ld.lld", root / "ld.lld"))
    candidates.append(bisheng.with_name("ld.lld"))
    return next((str(path) for path in candidates if os.access(path, os.X_OK)), None)


def inspect(binary, readelf, objdump):
    result = {"binary": binary.name}
    elf = binary.with_suffix(".elf.txt")
    result["readelf_exit"] = run([readelf, "-hSWsr", binary], elf)
    if result["readelf_exit"] == 0:
        contents = elf.read_text(encoding="utf-8", errors="replace")
        match = re.search(r"^\s*Type:\s*(.*)$", contents, re.MULTILINE)
        result["elf_type"] = match[1].strip() if match else None
        result["jti_relocations"] = [
            line.strip() for line in contents.splitlines()
            if "JTI0_0" in line and " + " in line
        ]
    if objdump:
        sass = binary.with_suffix(".sass")
        result["objdump_exit"] = run([objdump, "--sass", binary], sass)
        if result["objdump_exit"] == 0:
            code = sass.read_text(encoding="utf-8", errors="replace")
            aic = code.partition("<main_kernel_mix_aic>:")[2].partition("<main_kernel_mix_aiv>:")[0]
            result["aic_jump_table_instructions"] = [
                line.strip() for line in aic.splitlines()
                if re.match(r"\s*(158|15c|160|164|168|16c|1b8|1bc|1c0):", line, re.IGNORECASE)
            ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Captured device-input.asc")
    parser.add_argument("--out", type=Path, required=True, help="New result directory")
    parser.add_argument("--ld-lld", help="Explicit path to the CCE-capable CANN linker")
    args = parser.parse_args()
    data = args.source.read_bytes()

    import tilelang
    from tilelang.contrib import bisheng
    from tilelang.env import TILELANG_TEMPLATE_PATH

    compiler = Path(bisheng.find_bisheng_path()).resolve()
    linker = args.ld_lld or linker_path(compiler)
    readelf = shutil.which("readelf")
    if not linker or not readelf:
        parser.error("CANN ld.lld and readelf are required; use --ld-lld for the CANN linker")
    objdump = shutil.which("msobjdump")
    options = bisheng.get_bisheng_compile_options("dav-3510", ["-I" + TILELANG_TEMPLATE_PATH])
    command = [compiler, *options, "--cce-aicore-only"]
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    # All three paths use identical source bytes, templates, architecture and optimization flags.
    source = root / "device-input.asc"
    source.write_bytes(data)
    summary = {
        "tilelang": tilelang.__version__, "source_sha256": hashlib.sha256(data).hexdigest(),
        "bisheng": str(compiler), "explicit_linker": linker, "compile_options": options,
        "cases": {},
    }
    run([compiler, "--version"], root / "bisheng-version.txt")
    run([linker, "--version"], root / "ld-lld-version.txt")
    for name, extra in (
        ("legacy-two-stage", ()),
        ("single-stage", ("--cce-disable-device-cvlink-mmap",)),
        ("single-stage-with-mmap", ()),
    ):
        directory = root / name
        directory.mkdir()
        binary = directory / "kernel.aibin"
        legacy = name == "legacy-two-stage"
        target = directory / "kernel.rel.o" if legacy else binary
        result = {"compile_exit": run([*command, *extra, source, "-o", target], directory / "compile.log")}
        if legacy and result["compile_exit"] == 0:
            result["relocatable"] = inspect(target, readelf, None)
            result["link_exit"] = run(
                [linker, "-m", "aicorelinux", "-Ttext", "0", "--no-mmap-output-file", target, "-o", binary],
                directory / "link.log",
            )
        if binary.is_file():
            result.update(inspect(binary, readelf, objdump))
        summary["cases"][name] = result
    report = json.dumps(summary, indent=2)
    (root / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
