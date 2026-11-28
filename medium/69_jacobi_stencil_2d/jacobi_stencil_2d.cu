#include <cuda_runtime.h>

__global__ void jacobi_stencil_kernel(const float* input, float* output, int rows, int cols) {
    int i = blockDim.y * blockIdx.y + threadIdx.y;
    int j = blockDim.x * blockIdx.x + threadIdx.x;

    if (i >= rows || j >= cols) {
        return;
    }

    if (i < rows - 1 && j < cols - 1 && i >= 1 && j >= 1) {
        int t = (i - 1) * cols + j;
        int l = i * cols + j - 1;
        int r = i * cols + j + 1;
        int b = (i + 1) * cols + j;
        output[i * cols + j] = 0.25f * (input[t] + input[l] + input[r] + input[b]);
    } else {
        output[i * cols + j] = input[i * cols + j];
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int rows, int cols) {
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((cols + threadsPerBlock.x - 1 ) / threadsPerBlock.x,
                       (rows + threadsPerBlock.y - 1 ) / threadsPerBlock.y);
    jacobi_stencil_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, rows, cols);
    cudaDeviceSynchronize();
}
