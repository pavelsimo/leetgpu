#include <cuda_runtime.h>

__global__ void count_element_kernel(const int* input, int* output, int N, int K) {
    int tid = threadIdx.x;
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    extern __shared__ int t[];
    t[tid] = (i < N) ? ((input[i] == K) ? 1: 0) : 0;
    __syncthreads();

    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            t[tid] += t[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(output, t[0]);
    }
}

// input, output are device pointers
extern "C" void solve(const int* input, int* output, int N, int K) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
    size_t sharedBytes = threadsPerBlock * sizeof(int);
    count_element_kernel<<<blocksPerGrid, threadsPerBlock, sharedBytes>>>(input, output, N, K);
    cudaDeviceSynchronize();
}
