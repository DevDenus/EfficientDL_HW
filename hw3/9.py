import torch
import triton
import triton.language as tl

@triton.jit
def _flashatt_kernel(q_ptr, k_ptr, v_ptr, out_ptr, T, B1: tl.constexpr, LOG2E: tl.constexpr):
    for i in range(tl.cdiv(T, B1)):
        row_max = tl.full((B1,), -float("inf"), dtype=out_ptr.dtype.element_ty)
        row_sum = tl.zeros((B1,), dtype=out_ptr.dtype.element_ty)
        acc = tl.zeros((B1,), dtype=out_ptr.dtype.element_ty)
        offset1 = i*B1 + tl.arange(0, B1)
        mask1 = offset1 < T
        q_tile = tl.load(q_ptr + offset1, mask1, 0)
        for j in range(tl.cdiv(T, B1)):
            offset2 = j*B1 + tl.arange(0, B1)
            mask2 = offset2 < T
            k_tile = tl.load(k_ptr + offset2, mask2, 0)
            v_tile = tl.load(v_ptr + offset2, mask2, 0)
            s = q_tile[:, None] * k_tile[None, :]
            s = tl.where(mask2[None, :], s, -float('inf'))

            new_row_max = tl.maximum(row_max, tl.max(s, 1))
            alpha = tl.exp2((row_max - new_row_max) * LOG2E)
            p = tl.exp2((s - new_row_max[:, None]) * LOG2E)

            row_sum = row_sum * alpha + tl.sum(p, 1)
            acc = acc * alpha
            acc += tl.sum(p * v_tile[None, :], 1)

            row_max = new_row_max

        out = acc / row_sum
        tl.store(out_ptr + offset1, out, mask1)



def flashatt_triton(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    T = q.numel()
    B1 = 64
    grid = ((1,))
    res = torch.empty((T,)).cuda()
    _flashatt_kernel[grid](
        q, k, v, res, T, B1, 1.4426950408889634
    )
    return res

if __name__ == "__main__":
    q = torch.randn((128,)).cuda()
    k = torch.randn((128,)).cuda()
    v = torch.randn((128,)).cuda()
    print(flashatt_triton(q, k, v))
