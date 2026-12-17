import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 64, 'BLOCK_K': 32}, num_stages=2, num_warps=4),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64, 'BLOCK_K': 32}, num_stages=2, num_warps=4),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 128, 'BLOCK_K': 32}, num_stages=2, num_warps=4),
    ],
    key=['M', 'N', 'K'],
)
@triton.jit
def matmul_autotune_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    c = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    
    for i in range(tl.cdiv(K, BLOCK_K)):
        off_a_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        off_b_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        off_k = i*BLOCK_K + tl.arange(0, BLOCK_K)

        off_a = off_a_m[:, None]*stride_am + off_k[None,:]*stride_ak
        off_b = off_k[:, None]*stride_bk + off_b_n[None,:]*stride_bn

        mask_a = (off_a_m[:, None] < M) & (off_k[None,:] < K)
        mask_b = (off_k[:, None] < K) & (off_b_n[None,:] < N)

        a = tl.load(a_ptr+off_a, mask=mask_a, other=0.0)
        b = tl.load(b_ptr+off_b, mask=mask_b, other=0.0)

        a = tl.reshape(a, (BLOCK_M, BLOCK_K))
        b = tl.reshape(b, (BLOCK_K, BLOCK_N))

        c += tl.dot(a, b, input_precision='ieee')

    off_c_m = pid_m*BLOCK_M + tl.arange(0, BLOCK_M)
    off_c_n = pid_n*BLOCK_N + tl.arange(0, BLOCK_N)
    off_c = off_c_m[:, None]*stride_cm + off_c_n[None, :]*stride_cn
    mask_c = (off_c_m[:, None] < M) & (off_c_n[None, :] < N)
    tl.store(c_ptr+off_c, c, mask=mask_c)


def solve(A: torch.Tensor, B: torch.Tensor, out: torch.Tensor) -> None:
    """Launch the autotuned matmul kernel: out = A @ B."""
    M, K = A.shape
    K2, N = B.shape
    grid = lambda META: (triton.cdiv(M, META['BLOCK_M']), triton.cdiv(N, META['BLOCK_N']))
    matmul_autotune_kernel[grid](
        A, B, out,
        M=M, N=N, K=K,
        stride_am=A.stride(0), stride_ak=A.stride(1),
        stride_bk=B.stride(0), stride_bn=B.stride(1),
        stride_cm=out.stride(0), stride_cn=out.stride(1),
    )