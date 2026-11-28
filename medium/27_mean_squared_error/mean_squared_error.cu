#include <cuda_runtime.h>

__global__ void squared_error_kernel(const float* predictions, const float* targets, float* mse, int N) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    int tid = threadIdx.x;
    __shared__ float t[256];
    float diff = (predictions[i] - targets[i]);
    t[tid] = (i < N) ? diff * diff: 0.0f;
    __syncthreads();

    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            t[tid] += t[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(mse, t[0]);
    }
}

__global__ void mean_kernel(float *mse, int N) {
    *mse /= N;
}

// predictions, targets, mse are device pointers
extern "C" void solve(const float* predictions, const float* targets, float* mse, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
    squared_error_kernel<<<blocksPerGrid, threadsPerBlock>>>(predictions, targets, mse, N);
    mean_kernel<<<1, 1>>>(mse, N);
    cudaDeviceSynchronize();
}
