import torch
import triton
import triton.language as tl

@triton.jit
def _long_sum_kernel(x_ptr, out_ptr, N0, T, B1: tl.constexpr):
    pid = tl.program_id(0)
    accum = tl.zeros((B1,), dtype=out_ptr.dtype.element_ty)
    for i in range(tl.cdiv(T, B1)):
        offset = B1*i + tl.arange(0, B1)
        mask = offset < T
        global_offset = T*pid + offset
        x_tile = tl.load(x_ptr + global_offset, mask, 0)
        accum += x_tile

    tl.store(out_ptr + pid, tl.sum(accum, 0))


def sum_triton(x: torch.Tensor) -> torch.Tensor:
    N0, T = x.shape
    B1 = 64
    grid = ((N0,))
    out = torch.zeros((N0)).cuda()
    _long_sum_kernel[grid](
        x, out, N0, T, B1
    )
    return out

if __name__ == "__main__":
    x = torch.arange(0, 36).reshape(4, 9).cuda()
    print(sum_triton(x))
