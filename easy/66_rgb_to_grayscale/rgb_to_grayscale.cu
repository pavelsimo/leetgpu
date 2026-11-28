#include <cuda_runtime.h>

__global__ void rgb_to_grayscale_kernel(const float* input, float* output, int width, int height) {
    int pixel = blockDim.x * blockIdx.x + threadIdx.x;
    if (pixel < width * height) {
        int idx = pixel * 3;
        float R = input[idx];
        float G = input[idx + 1];
        float B = input[idx + 2];
        output[pixel] = 0.299 * R + 0.587 * G + 0.114 * B;
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int width, int height) {
    int total_pixels = width * height;
    int threadsPerBlock = 256;
    int blocksPerGrid = (total_pixels + threadsPerBlock - 1) / threadsPerBlock;

    rgb_to_grayscale_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, width, height);
    cudaDeviceSynchronize();
}
