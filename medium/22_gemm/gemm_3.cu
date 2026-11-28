#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define BLOCKSIZE 32

__global__ void gemm_kernel(const half* A, const half* B, half* C, int M, int N, int K, float alpha, float beta) {
    const int threadRow = threadIdx.x / BLOCKSIZE;
    const int threadCol = threadIdx.x % BLOCKSIZE;
    int row = blockIdx.x * BLOCKSIZE + threadRow;
    int col = blockIdx.y * BLOCKSIZE + threadCol;
    
    __shared__ half As[BLOCKSIZE * BLOCKSIZE];
    __shared__ half Bs[BLOCKSIZE * BLOCKSIZE];

    float sum = 0.0f;
    for (int tile = 0; tile < K; tile += BLOCKSIZE) {
        const int aCol = tile + threadCol;
        const int bRow = tile + threadRow;

        As[threadRow * BLOCKSIZE + threadCol] = 
            (row < M && aCol < K) ? A[row * K + aCol] : __float2half(0.0f);
        Bs[threadRow * BLOCKSIZE + threadCol] = 
            (bRow < K && col < N) ? B[bRow * N + col] : __float2half(0.0f);
        __syncthreads();

        for (int d = 0; d < BLOCKSIZE; ++d) {
            sum += __half2float(As[threadRow * BLOCKSIZE + d]) *
                   __half2float(Bs[d * BLOCKSIZE + threadCol]);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        const float c = __half2float(C[row * N + col]);
        C[row * N + col] = __float2half(alpha * sum + beta * c);
    }
}

// A, B, and C are device pointers
extern "C" void solve(const half* A, const half* B, half* C, int M, int N, int K, float alpha, float beta) {
    dim3 threadsPerBlock(BLOCKSIZE * BLOCKSIZE);
    dim3 blocksPerGrid(
        (M + BLOCKSIZE - 1) / BLOCKSIZE,
        (N + BLOCKSIZE - 1) / BLOCKSIZE
    );
    gemm_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, M, N, K, alpha, beta);
    cudaDeviceSynchronize();
}
