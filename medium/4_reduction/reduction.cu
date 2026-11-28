#include <cuda_runtime.h>

__global__ void reduce(const float* input, float* output, int N) {
    int tid = threadIdx.x;
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    __shared__ float a[256];
    a[tid] = (i < N) ? input[i] : 0.0f;
    __syncthreads();

    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            a[tid] += a[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(output, a[0]); 
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
    reduce<<<blocksPerGrid, threadsPerBlock>>>(input, output, N);
    cudaDeviceSynchronize();
}
