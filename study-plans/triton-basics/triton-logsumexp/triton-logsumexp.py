import torch
import triton
import triton.language as tl


@triton.jit
def logsumexp_kernel(x_ptr, out_ptr, x_row_stride, n_cols, BLOCK_SIZE: tl.constexpr):
    # Write code here
    row_idx = tl.program_id(axis=0)
    cols = tl.arange(0, BLOCK_SIZE)
    x_offset = row_idx*x_row_stride+cols
    mask = cols < n_cols
    x = tl.load(x_ptr+x_offset, mask=mask, other=-float('inf'))

    out = tl.log(tl.sum(tl.exp(x)))
    tl.store(out_ptr+row_idx, out)


def solve(x: torch.Tensor, out: torch.Tensor) -> None:
    """Launch logsumexp_kernel with one program per row."""
    M, N = x.shape
    BLOCK_SIZE = triton.next_power_of_2(N)
    grid = (M,)
    logsumexp_kernel[grid](
        x, out, x.stride(0), N, BLOCK_SIZE=BLOCK_SIZE,
    )