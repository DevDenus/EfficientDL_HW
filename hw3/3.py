import torch
import triton
import triton.language as tl

@triton.jit
def _outer_add_kernel(x_ptr, y_ptr, z_ptr, N0: tl.constexpr, N1: tl.constexpr):
    row_ids = tl.arange(0, N1)
    col_ids = tl.arange(0, N0)

    x = tl.load(x_ptr + col_ids)
    y = tl.load(y_ptr + row_ids)

    out = y[:, None] + x[None, :]
    offs = row_ids[:, None]*N0 + col_ids[None, :]
    tl.store(z_ptr + offs, out)


def outer_vector_add_triton(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    N0, N1 = x.numel(), y.numel()
    grid = (1,)
    z = torch.empty((N1, N0)).cuda()
    _outer_add_kernel[grid](
        x, y, z, N0, N1
    )
    return z


if __name__ == "__main__":
    x = torch.arange(0, 128).cuda()
    y = torch.arange(0, 256).cuda()
    print(outer_vector_add_triton(x, y))
