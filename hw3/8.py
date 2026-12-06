import torch
import triton
import triton.language as tl

@triton.jit
def _long_softmax_kernel(x_ptr, out_ptr, N0, T, B1: tl.constexpr):
    pid = tl.program_id(0)

    row_max = -float("inf")
    for i in range(tl.cdiv(T, B1)):
        offset = B1*i + tl.arange(0, B1)
        mask = offset < T
        global_offset = T*pid + offset
        x_tile = tl.load(x_ptr + global_offset, mask, 0)
        tile_max = tl.max(x_tile)
        row_max = tl.maximum(row_max, tile_max)

    accum = tl.zeros((B1,), dtype=out_ptr.dtype.element_ty)
    for i in range(tl.cdiv(T, B1)):
        offset = B1*i + tl.arange(0, B1)
        mask = offset < T
        global_offset = T*pid + offset
        x_tile = tl.load(x_ptr + global_offset, mask, -float("inf"))
        exp_x = tl.exp2((x_tile - row_max) * 1.4426950408889634)
        accum += exp_x
    exp_sum = tl.sum(accum, 0)

    for i in range(tl.cdiv(T, B1)):
        offset = B1*i + tl.arange(0, B1)
        mask = offset < T
        global_offset = T*pid + offset
        x_tile = tl.load(x_ptr + global_offset, mask, -float("inf"))
        exp_x = tl.exp2((x_tile - row_max) * 1.4426950408889634)
        norm_x = exp_x / exp_sum
        tl.store(out_ptr + global_offset, norm_x, mask)

def softmax_triton(x: torch.Tensor) -> torch.Tensor:
    N0, T = x.shape
    B1 = 64
    grid = ((N0,))
    out = torch.zeros((N0, T)).cuda()
    _long_softmax_kernel[grid](
        x, out, N0, T, B1
    )
    return out

if __name__ == "__main__":
    x = torch.arange(0, 36, dtype=torch.float32).reshape(4, 9).cuda()
    print(softmax_triton(x))
