#include <cuda_runtime.h>

__global__ void histogram_kernel(const int* input, int* histogram, int N, int num_bins) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ int freq[1024];
    for (int i = threadIdx.x; i < num_bins; i += blockDim.x) {
        freq[i] = 0;
    }
    __syncthreads();

    if (idx < N) {
        atomicAdd(&freq[input[idx]], 1);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < num_bins; i += blockDim.x) {
        atomicAdd(&histogram[i], freq[i]);
    }
}

// input, histogram are device pointers
extern "C" void solve(const int* input, int* histogram, int N, int num_bins) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    cudaMemset(histogram, 0, num_bins * sizeof(int));
    histogram_kernel<<<blocks, threads>>>(input, histogram, N, num_bins);
    cudaDeviceSynchronize();
}
