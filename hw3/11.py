import torch, math
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=1),
        triton.Config({}, num_warps=2),
        triton.Config({}, num_warps=4),
        triton.Config({}, num_warps=8),
    ],
    key=["n_elements"],
)
@triton.jit
def _quantize_rowwise(x_ptr, output_ptr, output_maxs, n_elements,
                      BLOCK_SIZE: tl.constexpr, P2: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, P2)
    mask = offs < BLOCK_SIZE
    global_offset = pid * BLOCK_SIZE + offs

    x = tl.load(x_ptr + global_offset, mask=mask, other=0).to(tl.float32)
    row_max = tl.max(tl.abs(x), 0)
    # обычный / в тритоне приближённый, на границах округления расходится с torch
    q = libdevice.rint(127.0 * tl.fdiv(x, row_max, ieee_rounding=True))
    tl.store(output_ptr + global_offset, q.to(tl.int8), mask=mask)
    tl.store(output_maxs + pid, row_max)


def quantize_rowwise(x: torch.Tensor):
    N_ROWS, N_COLS = x.shape
    P2 = int(2 ** math.ceil(math.log2(N_COLS)))
    q = torch.empty_like(x, dtype=torch.int8)
    absmaxs = torch.empty((N_ROWS,), dtype=torch.float16).cuda()
    grid = (N_ROWS,)
    _quantize_rowwise[grid](x, q, absmaxs, x.numel(), BLOCK_SIZE=N_COLS, P2=P2)
    return q, absmaxs


if __name__ == "__main__":
    x = torch.randn((4, 9)).cuda()
    print(quantize_rowwise(x))
