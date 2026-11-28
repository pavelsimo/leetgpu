#include <cuda_runtime.h>

__global__ void reduce(const float* input, float* output, int N) {
    __shared__ float t[32];
    int tid = threadIdx.x;
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    float val = 0.0f;;
    unsigned mask = 0xFFFFFFFFU;
    int lane = threadIdx.x % warpSize;
    int warpId = threadIdx.x / warpSize;

    int stride = gridDim.x * blockDim.x;
    while (idx + 7 * stride < N) {
        val += input[idx];
        val += input[idx + 1 * stride];
        val += input[idx + 2 * stride];
        val += input[idx + 3 * stride];
        val += input[idx + 4 * stride];
        val += input[idx + 5 * stride];
        val += input[idx + 6 * stride];
        val += input[idx + 7 * stride];
        idx += 8 * stride;
    }
    
    while (idx < N) {
        val += input[idx];
        idx += stride;
    }

    // 1st warp-shuffle reduction
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(mask, val, offset);
    }

    if (lane == 0) {
        t[warpId] = val;
    }
    __syncthreads(); // put warp results into shared memory

    if (warpId == 0) {
        val = (tid < blockDim.x / warpSize) ? t[lane] : 0.0f;
        // 2nd warp-shuffle reduction
        for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(mask, val, offset);
        }

        if (tid == 0) {
            atomicAdd(output, val);
        }
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    int threadsPerBlock  = 256;
    int elementsPerBlock = 256 * 8;   // each thread handles 8 elements = 2048 per block
    int blocksPerGrid    = (N + elementsPerBlock - 1) / elementsPerBlock;
    reduce<<<blocksPerGrid, threadsPerBlock>>>(input, output, N);
    cudaDeviceSynchronize();
}
