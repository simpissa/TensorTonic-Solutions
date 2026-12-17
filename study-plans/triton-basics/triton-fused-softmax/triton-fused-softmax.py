import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(x_ptr, out_ptr, x_row_stride, out_row_stride, n_cols, BLOCK_SIZE: tl.constexpr):
    # Write code here
    row_idx = tl.program_id(axis=0)
    cols = tl.arange(0, BLOCK_SIZE)
    x_offsets = row_idx*x_row_stride + cols
    mask = cols < n_cols
    x = tl.load(x_ptr+x_offsets, mask=mask, other=-float('inf'))

    x = tl.exp(x - tl.max(x))
    x /= tl.sum(x)

    out_offsets = row_idx*out_row_stride + cols
    tl.store(out_ptr+out_offsets, x, mask=mask)
    
    


def solve(x: torch.Tensor, out: torch.Tensor) -> None:
    """Launch softmax_kernel with one program per row."""
    M, N = x.shape
    BLOCK_SIZE = triton.next_power_of_2(N)
    grid = (M,)
    softmax_kernel[grid](
        x, out, x.stride(0), out.stride(0), N, BLOCK_SIZE=BLOCK_SIZE,
    )