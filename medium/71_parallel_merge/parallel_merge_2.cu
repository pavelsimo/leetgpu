#include <cuda_runtime.h>

__device__ __forceinline__ int lower_bound(const float *arr, float target, int N) {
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

__device__ __forceinline__ int upper_bound(const float *arr, float target, int N) {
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

__global__ void merge(const float *A, const float *B, float *C, int M, int N) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < M) {
        int idx = i + lower_bound(B, A[i], N);
        C[idx] = A[i];
    } else if (i < M + N) {
        int j = i - M;
        int idx = j + upper_bound(A, B[j], M);
        C[idx] = B[j];
    }
}

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int M, int N) {
    int threads = 256;
    merge<<<(M + N + threads - 1) / threads, threads>>>(A, B, C, M, N);
    cudaDeviceSynchronize();
}
