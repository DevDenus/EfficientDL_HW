import torch
import triton
import triton.language as tl

@triton.jit
def _mul_relu_block_kernel(x_ptr, y_ptr, z_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)

    offs0 = pid0 * B0 + tl.arange(0, B0)
    offs1 = pid1 * B1 + tl.arange(0, B1)
    mask0 = offs0 < N0
    mask1 = offs1 < N1

    x = tl.load(x_ptr + offs0, mask0, other=0)
    y = tl.load(y_ptr + offs1, mask1, other=0)

    out = tl.maximum(x[None, :] * y[:, None], 0)

    offs = offs1[:, None] * N0 + offs0[None, :]
    tl.store(z_ptr + offs, out, mask=mask0[None, :]&mask1[:, None])



def mul_relu_block_triton(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    N0, N1 = x.numel(), y.numel()
    B0, B1 = 128, 128

    z = torch.empty((N1, N0)).cuda()
    grid = (triton.cdiv(N0, B0), triton.cdiv(N1, B1))
    _mul_relu_block_kernel[grid](
        x, y, z, N0, N1, B0, B1
    )
    return z

if __name__ == "__main__":
    x = torch.arange(0, 10).cuda()
    y = torch.arange(-5, 6).cuda()
    print(mul_relu_block_triton(x, y))
