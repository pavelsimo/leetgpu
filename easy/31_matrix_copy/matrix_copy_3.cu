#include <cuda_runtime.h>

__global__ void copy_matrix_kernel(const float* A, float* B, int total) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int base = idx * 4;
    
    if (base + 3 < total) {
        reinterpret_cast<float4*>(B)[idx] = reinterpret_cast<const float4*>(A)[idx];
    } else if (base < total) {
        // fewer than 4 elements left
        for (int k = base; k < total; ++k) {
            B[k] = A[k];
        }
    }
}

extern "C" void solve(const float* A, float* B, int N) {
    int total = N * N;
    int threadsPerBlock = 256;
    int vecCount = (total + 3) / 4;  // number of float4-sized chunks (incl. partial tail)
    int blocksPerGrid = (vecCount + threadsPerBlock - 1) / threadsPerBlock;
    copy_matrix_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, total);
    cudaDeviceSynchronize();
}
