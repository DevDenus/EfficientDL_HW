import torch
import triton
import triton.language as tl

@triton.jit
def _outer_add_block_kernel(x_ptr, y_ptr, z_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    offs0 = pid0 * B0 + tl.arange(0, B0)
    offs1 = pid1 * B1 + tl.arange(0, B1)

    mask0 = offs0 < N0
    mask1 = offs1 < N1

    x = tl.load(x_ptr + offs0, mask=mask0, other=0)
    y = tl.load(y_ptr + offs1, mask=mask1, other=0)

    out = x[None, :] + y[:, None]
    offsets = offs1[:, None]*N0 + offs0[None, :]
    tl.store(z_ptr + offsets, out, mask=mask0[None, :] & mask1[:, None])



def add_vec_block_triton(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    N0, N1 = x.numel(), y.numel()
    B0, B1 = 128, 128
    grid = (triton.cdiv(N0, B0), triton.cdiv(N1, B1))
    z = torch.empty((N1, N0)).cuda()
    _outer_add_block_kernel[grid](
        x, y, z, N0, N1, B0, B1
    )
    return z


if __name__ == "__main__":
    x = torch.arange(0, 34).cuda()
    y = torch.arange(0, 200).cuda()
    print(add_vec_block_triton(x, y))
