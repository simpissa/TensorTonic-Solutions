import torch
import triton
import triton.language as tl


@triton.jit
def fused_matmul_bias_relu_kernel(
    a_ptr, b_ptr, bias_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    c = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    offset_bias = pid_n*BLOCK_N + tl.arange(0, BLOCK_N)
    mask_offset = offset_bias < N
    bias = tl.load(bias_ptr+offset_bias, mask=mask_offset)
    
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

    c += bias[None, :]
    c = tl.maximum(c, 0)
    
    tl.store(c_ptr+off_c, c, mask=mask_c)


def solve(A: torch.Tensor, B: torch.Tensor, bias: torch.Tensor, out: torch.Tensor) -> None:
    """Launch fused kernel: out = relu(A @ B + bias)."""
    M, K = A.shape
    K2, N = B.shape
    BLOCK_M = 64
    BLOCK_N = 64
    BLOCK_K = 32
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    fused_matmul_bias_relu_kernel[grid](
        A, B, bias, out,
        M, N, K,
        A.stride(0), A.stride(1),
        B.stride(0), B.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
    )