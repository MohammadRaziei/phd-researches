#ifndef BLELLOCH_CUH
#define BLELLOCH_CUH
// Header-style .cu: #include it from one of your .cu files.

// Mapping: logical index i (0..n-1) -> shared memory slot.
// Must be one-to-one and return a value in [0, size(n)). n is a power of two.

struct LinearMap {   // vanilla
    __host__ __device__ int operator()(int i, int) const { return i; }
    __host__ __device__ static int size(int n) { return n; }
};

struct PaddedMap {   // Harris padding, 32 banks
    __host__ __device__ int operator()(int i, int) const { return i + (i >> 5); }
    __host__ __device__ static int size(int n) { return n + (n >> 5); }
};

struct SwizzleMap {  // XOR swizzle
    __host__ __device__ int operator()(int i, int) const { return i ^ (i >> 5); }
    __host__ __device__ static int size(int n) { return n; }
};

struct BitReverseMap {  // n-1 - bitreverse(i)
    __host__ __device__ int operator()(int i, int n) const {
        unsigned r = 0;
#ifdef __CUDA_ARCH__
        r = __brev((unsigned)i) >> (__clz((unsigned)n) + 1);
#else
        for (int b = 1, x = i; b < n; b <<= 1, x >>= 1) r = (r << 1) | (x & 1);
#endif
        return n - 1 - (int)r;
    }
    __host__ __device__ static int size(int n) { return n; }
};

// Inclusive scan of each block of 1024 elements. size must be a multiple of 1024.
template <typename T, typename Map>
void gpuBlelloch(T* h_data, int size, Map map = Map(), float* kernel_time_ms = nullptr);

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA: %s (%s:%d)\n", cudaGetErrorString(e), __FILE__, __LINE__); \
    exit(EXIT_FAILURE); } } while (0)

template <typename T, typename Map>
__global__ void blellochKernel(T* ac, Map map) {
    extern __shared__ unsigned char raw[];
    T* s = reinterpret_cast<T*>(raw);
    const int n = blockDim.x;
    const int tid = threadIdx.x;
    const int base = blockIdx.x * n;
    T last = 0;

    s[map(tid, n)] = ac[base + tid];

    int offset = 1;
    for (int d = n >> 1; d > 0; d >>= 1) {       // up-sweep
        __syncthreads();
        if (tid < d) {
            const int ai = offset * (2 * tid + 1) - 1;
            const int bi = offset * (2 * tid + 2) - 1;
            s[map(bi, n)] += s[map(ai, n)];
        }
        offset <<= 1;
    }
    __syncthreads();
    if (tid == 0) {
        last = s[map(n - 1, n)];
        s[map(n - 1, n)] = 0;
    }
    for (int d = 1; d < n; d <<= 1) {            // down-sweep
        offset >>= 1;
        __syncthreads();
        if (tid < d) {
            const int ai = map(offset * (2 * tid + 1) - 1, n);
            const int bi = map(offset * (2 * tid + 2) - 1, n);
            const T t = s[ai];
            s[ai] = s[bi];
            s[bi] += t;
        }
    }
    __syncthreads();
    if (tid == 0) ac[base + n - 1] = last;
    else          ac[base + tid - 1] = s[map(tid, n)];
}

template <typename T, typename Map>
void gpuBlelloch(T* h_data, int size, Map map, float* kernel_time_ms) {
    const int block = 1024;
    if (size <= 0 || size % block) {
        fprintf(stderr, "gpuBlelloch: size must be a multiple of %d\n", block);
        exit(EXIT_FAILURE);
    }
    T* d_data;
    const size_t bytes = size * sizeof(T);
    CUDA_CHECK(cudaMalloc(&d_data, bytes));
    CUDA_CHECK(cudaMemcpy(d_data, h_data, bytes, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    blellochKernel<T, Map><<<size / block, block, Map::size(block) * sizeof(T)>>>(d_data, map);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    if (kernel_time_ms) CUDA_CHECK(cudaEventElapsedTime(kernel_time_ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    CUDA_CHECK(cudaMemcpy(h_data, d_data, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_data));
}

#endif
