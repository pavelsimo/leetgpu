#include <cuda_runtime.h>

__global__ void interleave_kernel(const float* A, const float* B, float* output, int N) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    const float* __restrict__ a = A;
    const float* __restrict__ b = B;
    float2* __restrict__ out = reinterpret_cast<float2*>(output);
    if (idx < N) {
        out[idx] = make_float2(a[idx], b[idx]);
    }
}

// A, B, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* output, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    interleave_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, output, N);
    cudaDeviceSynchronize();
}
