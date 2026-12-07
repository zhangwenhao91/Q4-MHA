"""Instrument one stage in the checked-in generated kernels."""

import sys
from pathlib import Path

# Source line numbers in qkt.h and kqt.h, plus the expected operation.
STAGES = {
    "score": ((196,), (202,), "asc_mmad"),
    "score-writeback": ((205,), (182,), "asc_copy_l0c2ub"),
    "softmax": ((266,), (256,), "main_kernel_simd_vf_2"),
    "pv": ((157,), (175,), "asc_mmad"),
    "pv-writeback": ((176,), (150,), "asc_copy_l0c2ub"),
    "q-load": ((166,), (143,), "asc_copy_l12l0"),
    "k-load": ((183,), (169,), "asc_copy_l12l0"),
    "pv-load": ((143, 190), (156, 196), "asc_copy_l12l0"),
    "q-gm": ((131,), (139,), "asc_copy_gm2l1"),
    "k-gm": ((151,), (189,), "asc_copy_gm2l1"),
    "v-gm": ((137,), (163,), "asc_copy_gm2l1"),
    "p-copy": ((259,), (249,), "asc_copy_ub2l1"),
    "accumulate": ((253,), (243,), "main_kernel_simd_vf_3"),
    "normalize": ((271,), (261,), "main_kernel_simd_vf_4"),
    "output": ((274,), (264,), "asc_copy_ub2gm"),
}

source, stage, destination = sys.argv[1:]
source = Path(source)
qkt_lines, kqt_lines, operation = STAGES[stage]
selected = qkt_lines if source.stem == "qkt" else kqt_lines
lines = source.read_text().splitlines()
for number in selected:
    if not lines[number - 1].lstrip().startswith(operation):
        raise SystemExit(f"{source}:{number}: expected {operation}")

for number in reversed(selected):
    statement = lines[number - 1].strip()
    lines[number - 1] = (
        "{\n"
        "  asc_sync();\n"
        "  const int64_t stage_start = mha_counter();\n"
        f"  {statement}\n"
        "  asc_sync();\n"
        "  stage_cycles += mha_counter() - stage_start;\n"
        "}"
    )
code = "\n".join(lines) + "\n"
code = code.replace("const int64_t start = mha_counter();", "int64_t stage_cycles = 0;")
vector = stage in {"softmax", "p-copy", "accumulate", "normalize", "output"}
code = code.replace("const int64_t elapsed = mha_counter() - start;", "")
# A positive sentinel preserves the host's missing-store check for idle subcores.
code = code.replace("cycles[0] = elapsed;", f"cycles[0] = {'1' if vector else 'stage_cycles'};")
code = code.replace("* 16] = elapsed;", f"* 16] = {'stage_cycles' if vector else '1'};")
Path(destination).write_text(code)
