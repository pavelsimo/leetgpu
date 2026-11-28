#include <cuda_runtime.h>

__global__ void copy_matrix_kernel(const float* A, float* B, int total) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    const float4* A4 = reinterpret_cast<const float4*>(A);
    const float4* B4 = reinterpret_cast<const float4*>(B);
    if (idx * 4 + 3  < total) {
        float4 a = A4[idx];
        float4 b = B4[idx];
        b.x = a.x;
        b.y = a.y;
        b.z = a.z;
        b.w = a.w;
        reinterpret_cast<float4*>(B)[idx] = b;
    }

    int rem = total - idx * 4;
    if (rem > 0 && rem < 4) {
        for (int k = 0; k < rem; ++k) {
            B[idx * 4 + k] = A[idx * 4 + k];
        }
    }  
}

// A, B are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, float* B, int N) {
    int total = N * N;
    int threadsPerBlock = 256;
    int blocksPerGrid = (total + threadsPerBlock - 1) / threadsPerBlock;
    copy_matrix_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, total);
    cudaDeviceSynchronize();
}
