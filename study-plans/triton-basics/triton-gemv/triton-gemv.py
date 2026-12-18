import torch
import triton
import triton.language as tl


@triton.jit
def gemv_kernel(
    a_ptr, x_ptr, out_ptr,
    M, N,
    stride_am, stride_an,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)

    off_am = pid_m*BLOCK_M + tl.arange(0, BLOCK_M)
    off_am_broadcast = off_am[:, None]*stride_am
    mask_am = off_am[:, None] < M

    out = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for i in range(tl.cdiv(N, BLOCK_N)):
        off_an = i*BLOCK_N + tl.arange(0, BLOCK_N)
        off_a = off_am_broadcast + off_an[None, :]*stride_an
        mask_a = mask_am & (off_an[None, :] < N)
        mask_n = off_an < N

        a = tl.load(a_ptr+off_a, mask=mask_a, other=0.0)
        x = tl.load(x_ptr+off_an, mask=mask_n, other=0.0)

        out += tl.sum(a * x[None, :], axis=-1)

    mask_out = off_am < M
    tl.store(out_ptr+off_am, out, mask=mask_out)
        


def solve(A: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> None:
    """Launch gemv_kernel: out = A @ x."""
    M, N = A.shape
    BLOCK_M = 32
    BLOCK_N = 64
    grid = (triton.cdiv(M, BLOCK_M),)
    gemv_kernel[grid](
        A, x, out,
        M, N,
        A.stride(0), A.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
    )