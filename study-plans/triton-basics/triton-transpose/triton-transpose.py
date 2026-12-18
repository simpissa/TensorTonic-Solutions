import torch
import triton
import triton.language as tl


@triton.jit
def transpose_kernel(
    a_ptr, out_ptr,
    M, N,
    stride_am, stride_an,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(axis=1)
    pid_m = tl.program_id(axis=0)

    off_an = pid_n*BLOCK_N + tl.arange(0, BLOCK_N)
    off_am = pid_m*BLOCK_M + tl.arange(0, BLOCK_M)

    off_a = off_am[:, None]*stride_am + off_an[None, :]*stride_an
    mask_a = (off_am[:, None] < M) & (off_an[None, :] < N)
    a = tl.load(a_ptr+off_a, mask=mask_a)

    off_out = off_am[:, None]*stride_on + off_an[None, :]*stride_om
    tl.store(out_ptr+off_out, a, mask=mask_a)


def solve(A: torch.Tensor, out: torch.Tensor) -> None:
    """Launch transpose_kernel: out[j, i] = A[i, j]."""
    M, N = A.shape
    BLOCK_M = 32
    BLOCK_N = 32
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    transpose_kernel[grid](
        A, out,
        M, N,
        A.stride(0), A.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
    )