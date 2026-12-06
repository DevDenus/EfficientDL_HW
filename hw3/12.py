import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 64,  "BLOCK_K": 64},  num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64,  "BLOCK_K": 64},  num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 128, "BLOCK_K": 64},  num_warps=4, num_stages=2)
    ],
    key=["B", "IN", "OUT"],
)
@triton.jit
def _forward_int8_fused_kernel(x_q_ptr, x_scale_ptr,
                               w_q_ptr, w_scale_ptr,
                               b_ptr, y_ptr,
                               B, IN, OUT,
                               BLOCK_M: tl.constexpr,
                               BLOCK_N: tl.constexpr,
                               BLOCK_K: tl.constexpr,
                               PER_CHANNEL: tl.constexpr):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)

    offs_m = pid0 * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid1 * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < B
    mask_n = offs_n < OUT

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for i in range(tl.cdiv(IN, BLOCK_K)):
        offs_k = i*BLOCK_K + tl.arange(0, BLOCK_K)
        mask_k = offs_k < IN
        x = tl.load(x_q_ptr + offs_m[:, None]*IN + offs_k[None, :], mask_m[:, None] & mask_k[None, :], 0)
        w = tl.load(w_q_ptr + offs_k[:, None]*OUT + offs_n[None, :], mask_k[:, None] & mask_n[None, :], 0)
        acc = tl.dot(x, w, acc, out_dtype=tl.int32)

    s_x = tl.load(x_scale_ptr)
    if PER_CHANNEL:
        s_w = tl.load(w_scale_ptr + offs_n, mask_n, 0)[None, :]
    else:
        s_w = tl.load(w_scale_ptr)
    out = acc.to(tl.float32) * (s_x * s_w)

    if b_ptr is not None:
        bias = tl.load(b_ptr + offs_n, mask_n, 0)
        out += bias.to(tl.float32)[None, :]

    offs = offs_m[:, None]*OUT + offs_n[None, :]
    tl.store(y_ptr + offs, out.to(tl.float16), mask_m[:, None] & mask_n[None, :])


def matmul_int8_fused(x_q: torch.Tensor,
                      x_scale: torch.Tensor,
                      w_q: torch.Tensor,
                      w_scale: torch.Tensor,
                      bias: torch.Tensor | None = None,
                      *, per_channel: bool = True) -> torch.Tensor:
    """Вернуть Y = dequant(X_q) @ dequant(W_q) + bias, dtype fp16, shape (B, OUT)."""
    B, IN = x_q.shape
    OUT = w_q.shape[1]
    y = torch.empty((B, OUT), dtype=torch.float16).cuda()
    grid = lambda meta: (triton.cdiv(B, meta["BLOCK_M"]), triton.cdiv(OUT, meta["BLOCK_N"]))
    _forward_int8_fused_kernel[grid](
        x_q, x_scale, w_q, w_scale, bias, y, B, IN, OUT, PER_CHANNEL=per_channel
    )
    return y


if __name__ == "__main__":
    x_q = torch.randint(-127, 128, (4, 9), dtype=torch.int8).cuda()
    w_q = torch.randint(-127, 128, (9, 5), dtype=torch.int8).cuda()
    x_scale = torch.tensor(0.01).cuda()
    w_scale = torch.rand((5,)).cuda() * 0.01
    bias = torch.randn((5,), dtype=torch.float16).cuda()
    print(matmul_int8_fused(x_q, x_scale, w_q, w_scale, bias))
