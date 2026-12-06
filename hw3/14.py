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
def _backward_dx_fused_kernel(dy_ptr, wq_ptr, w_scale_ptr, dx_ptr,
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
    mask_n = offs_n < IN

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for i in range(tl.cdiv(OUT, BLOCK_K)):
        offs_k = i*BLOCK_K + tl.arange(0, BLOCK_K)
        mask_k = offs_k < OUT
        dy = tl.load(dy_ptr + offs_m[:, None]*OUT + offs_k[None, :], mask_m[:, None] & mask_k[None, :], 0)
        w = tl.load(wq_ptr + offs_n[None, :]*OUT + offs_k[:, None], mask_k[:, None] & mask_n[None, :], 0)
        if PER_CHANNEL:
            s_w = tl.load(w_scale_ptr + offs_k, mask_k, 0)
            w = (w.to(tl.float32) * s_w[:, None]).to(tl.float16)
        else:
            w = w.to(tl.float16)
        acc = tl.dot(dy, w, acc)

    if not PER_CHANNEL:
        acc = acc * tl.load(w_scale_ptr)

    offs = offs_m[:, None]*IN + offs_n[None, :]
    tl.store(dx_ptr + offs, acc.to(tl.float16), mask_m[:, None] & mask_n[None, :])


def backward_dx_int8_fused(dy: torch.Tensor,
                           w_q: torch.Tensor,
                           w_scale: torch.Tensor,
                           *, per_channel: bool = True) -> torch.Tensor:
    """Вернуть dX = dY @ (dequant(W_q))^T, dtype fp16, shape (B, IN)."""
    B, OUT = dy.shape
    IN = w_q.shape[0]
    dx = torch.empty((B, IN), dtype=torch.float16).cuda()
    grid = lambda meta: (triton.cdiv(B, meta["BLOCK_M"]), triton.cdiv(IN, meta["BLOCK_N"]))
    _backward_dx_fused_kernel[grid](
        dy, w_q, w_scale, dx, B, IN, OUT, PER_CHANNEL=per_channel
    )
    return dx


if __name__ == "__main__":
    dy = torch.randn((4, 5), dtype=torch.float16).cuda()
    w_q = torch.randint(-127, 128, (9, 5), dtype=torch.int8).cuda()
    w_scale = torch.rand((5,)).cuda() * 0.01
    print(backward_dx_int8_fused(dy, w_q, w_scale))
