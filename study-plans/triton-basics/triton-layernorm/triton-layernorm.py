import torch
import triton
import triton.language as tl


@triton.jit
def layernorm_fwd_kernel(
    x_ptr, gamma_ptr, beta_ptr, out_ptr,
    stride_x_row, stride_out_row,
    N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(axis=0)

    off_x = row_idx*stride_x_row + tl.arange(0, BLOCK_SIZE)
    mask_x = tl.arange(0, BLOCK_SIZE) < N
    x = tl.load(x_ptr+off_x, mask=mask_x, other=0.0)

    mean = tl.sum(x) / N
    x = tl.where(mask_x, x - mean, 0.0)
    var = tl.sum(x*x) / N

    out = x * tl.math.rsqrt(var+eps)

    off_gamma = tl.arange(0, BLOCK_SIZE)
    mask_gamma = off_gamma < N
    gamma = tl.load(gamma_ptr+off_gamma, mask=mask_gamma)
    beta = tl.load(beta_ptr+off_gamma, mask=mask_gamma)

    out = out * gamma + beta
    
    off_out = row_idx*stride_out_row + tl.arange(0, BLOCK_SIZE)
    off_mask = tl.arange(0, BLOCK_SIZE) < N
    tl.store(out_ptr+off_out, out, mask=off_mask)

def solve(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, out: torch.Tensor, eps: float) -> None:
    """Launch the LayerNorm forward kernel: one program per row."""
    M, N = x.shape
    BLOCK_SIZE = triton.next_power_of_2(N)
    grid = (M,)
    layernorm_fwd_kernel[grid](
        x, gamma, beta, out,
        x.stride(0), out.stride(0),
        N, eps,
        BLOCK_SIZE=BLOCK_SIZE,
    )