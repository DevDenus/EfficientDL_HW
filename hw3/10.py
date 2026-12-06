import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 2048}, num_stages=1),
    ],
    key=["n_elements"],
)
@triton.jit
def _quantize_global(x_ptr, absmax_inv_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    absmax_inv = tl.load(absmax_inv_ptr)
    x = tl.load(x_ptr + offsets, mask=mask, other=0).to(tl.float32)
    q = libdevice.rint(127.0 * (x * absmax_inv))
    tl.store(output_ptr + offsets, q.to(tl.int8), mask=mask)


def quantize_global(x: torch.Tensor):
    assert x.is_cuda, 'Тензор должен быть на GPU (CUDA).'
    n_elements = x.numel()
    absmax = x.abs().max().reshape(1)
    absmax_inv = 1.0 / absmax.float()
    q = torch.empty_like(x, dtype=torch.int8)
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _quantize_global[grid](x, absmax_inv, q, n_elements)
    return q, absmax


if __name__ == "__main__":
    x = torch.randn((4, 9)).cuda()
    print(quantize_global(x))
