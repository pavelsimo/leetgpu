#include <cuda_runtime.h>

__device__ int lower_bound(const float *arr, float target, int N) {
    int lo = 0;
    int hi = N - 1;
    int res = N;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (arr[mid] >= target) {
            res = mid;
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    } 
    return res;
}

__device__ int upper_bound(const float *arr, float target, int N) {
    int lo = 0;
    int hi = N - 1;
    int res = N;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (arr[mid] > target) {
            res = mid;
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    } 
    return res;
}

__global__ void mergeA(const float *A, const float *B, float *C, int M, int N) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < M) {
        int idx = i + lower_bound(B, A[i], N);
        C[idx] = A[i];
    }
}

__global__ void mergeB(const float *A, const float *B, float *C, int M, int N) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < N) {
        int idx = i + upper_bound(A, B[i], M);
        C[idx] = B[i];
    }
}

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int M, int N) {
    int threads = 256;

    // launch each on its own non-blocking stream
    cudaStream_t streamA, streamB;
    cudaStreamCreateWithFlags(&streamA, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&streamB, cudaStreamNonBlocking);

    mergeA<<<(M + threads - 1) / threads, threads, 0, streamA>>>(A, B, C, M, N);
    mergeB<<<(N + threads - 1) / threads, threads, 0, streamB>>>(A, B, C, M, N);

    // waits for both streams
    cudaDeviceSynchronize();  
    cudaStreamDestroy(streamA);
    cudaStreamDestroy(streamB);
}
