import torch
import triton
import triton.language as tl

@triton.jit
def _mul_relu_block_back_kernel(x_ptr, y_ptr, dz_ptr, dx_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)

    offs0 = pid0 * B0 + tl.arange(0, B0)
    offs1 = pid1 * B1 + tl.arange(0, B1)
    mask0 = offs0 < N0
    mask1 = offs1 < N1

    offs = offs1[:, None] * N0 + offs0
    mask = mask0[None, :] & mask1[:, None]

    x = tl.load(x_ptr + offs0, mask0, 0)
    y = tl.load(y_ptr + offs1, mask1, 0)
    dz = tl.load(dz_ptr + offs, mask, 0)

    u = y[:, None] * x[None, :]
    relu_mask = u > 0
    g = tl.where(relu_mask, y[:, None]*dz, 0)
    tl.atomic_add(dx_ptr + offs0, tl.sum(g, 0), mask0)


def mul_relu_block_back_triton(x: torch.Tensor, y: torch.Tensor, dz: torch.Tensor) -> torch.Tensor:
    N0, N1 = x.numel(), y.numel()
    B0, B1 = 128, 128

    dx = torch.zeros_like(x)
    grid = (triton.cdiv(N0, B0), triton.cdiv(N1, B1))
    _mul_relu_block_back_kernel[grid](
        x, y, dz, dx, N0, N1, B0, B1
    )
    return dx

if __name__ == "__main__":
    x = torch.arange(-10, 11).cuda()
    y = torch.arange(5, 15).cuda()
    dz = torch.randn((y.numel(), x.numel())).cuda()
    print(mul_relu_block_back_triton(x, y, dz))
