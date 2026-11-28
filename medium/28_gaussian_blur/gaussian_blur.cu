#include <cuda_runtime.h>

__global__ void gaussian_blur_kernel(const float* input, const float* kernel, float* output, int input_rows, 
                                     int input_cols, int kernel_rows, int kernel_cols) {
    int i = blockDim.y * blockIdx.y + threadIdx.y;
    int j = blockDim.x * blockIdx.x + threadIdx.x;
    int kh = kernel_rows;
    int kw = kernel_cols;
    int half_kh = kh / 2;
    int half_kw = kw / 2;
    if (i < input_rows && j < input_cols) {
        float sum = 0.0f;
        for (int m = -half_kh; m <= half_kh; ++m) {
            for (int n = -half_kw; n <= half_kw; ++n) {
               int r = i + m;
               int c = j + n;
               if (r < 0 || r >= input_rows || c < 0 || c >= input_cols) {
                   continue;
               }
               sum += input[r * input_cols + c] * kernel[(m + half_kh) * kernel_cols + n + half_kw];
            }
        }
        output[i * input_cols + j] = sum;
    }
}

// input, kernel, output are device pointers
extern "C" void solve(const float* input, const float* kernel, float* output, int input_rows, 
                      int input_cols, int kernel_rows, int kernel_cols) {
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((input_cols + threadsPerBlock.x - 1 ) / threadsPerBlock.x,
                       (input_rows + threadsPerBlock.y - 1 ) / threadsPerBlock.y);
    gaussian_blur_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, kernel, output, 
                           input_rows, input_cols, kernel_rows, kernel_cols);
    cudaDeviceSynchronize();
}
