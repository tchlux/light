#include <hip/hip_runtime.h>

// A large, coalesced, read-only stream. Every vector contributes to the result.
static __global__ void stream_read(const uint4 *data, unsigned count, uint4 *out) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned stride = gridDim.x * blockDim.x;
    uint4 sum{};
    for (unsigned i = id; i < count; i += stride) {
        const uint4 word = data[i];
        sum.x ^= word.x;
        sum.y ^= word.y;
        sum.z ^= word.z;
        sum.w ^= word.w;
    }
    out[id] = sum;
}

extern "C" hipError_t bench_read_weights(const void *data, unsigned count, void *out) {
    stream_read<<<count == 1 ? 1 : 1024, 256>>>((const uint4 *)data, count, (uint4 *)out);
    return hipGetLastError();
}
