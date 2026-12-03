"""Check the dispatched Ascend MHA paths against PyTorch SDPA."""

import torch
import torch_npu  # noqa: F401

from example_mha import compile_mha, ref_program


STATIC_SHAPES = (
    (128, 128),
    (1024, 1024),
    (4096, 4096),
    (7168, 7168),
    (8192, 16384),
    (32768, 32768),
    (65536, 65536),
)
# Reuse one dynamic launcher across two independent Q/KV length pairs.
DYNAMIC_SHAPES = ((4097, 4096), (4097, 256))
REFERENCE_ROWS = 256
RELATIVE_LIMIT = 0.05


def check(kernel, q_len, kv_len, mode):
    device = torch.device("npu")
    torch.manual_seed(42)
    q = torch.randn((q_len, 128), dtype=torch.bfloat16, device=device)
    k = torch.randn((kv_len, 128), dtype=torch.bfloat16, device=device)
    v = torch.randn_like(k)
    output = kernel(q, k, v)
    tag = f"{mode} q={q_len} kv={kv_len}"
    assert output.shape == q.shape and output.dtype == torch.float32, tag
    assert torch.isfinite(output).all().item(), f"{tag}: non-finite output"

    max_error = torch.zeros((), device=device, dtype=torch.float32)
    max_expected = torch.zeros_like(max_error)
    for start in range(0, q_len, REFERENCE_ROWS):
        stop = min(start + REFERENCE_ROWS, q_len)
        # Noncausal attention rows are independent. Keep the full KV range.
        expected = ref_program(q[start:stop], k, v)
        max_error = torch.maximum(max_error, (output[start:stop] - expected).abs().max())
        max_expected = torch.maximum(max_expected, expected.abs().max())

    absolute = max_error.item()
    relative = absolute / max(max_expected.item(), 1e-30)
    print(f"{tag}: max_abs={absolute:.6g} rel={relative:.6g}", flush=True)
    assert relative < RELATIVE_LIMIT, f"{tag}: rel={relative:.6g} >= {RELATIVE_LIMIT}"


@torch.no_grad()
def main():
    for q_len, kv_len in STATIC_SHAPES:
        check(compile_mha(q_len, kv_len), q_len, kv_len, "static")

    dynamic = compile_mha()
    for q_len, kv_len in DYNAMIC_SHAPES:
        check(dynamic, q_len, kv_len, "dynamic")


if __name__ == "__main__":
    main()
