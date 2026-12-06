#include "light_llama_mmq.h"
#include "light_stream.h"

/* This adapter is deliberately compiled inside the copied ggml-cuda target. */
#include "mmq.cuh"
#include "quantize.cuh"

#include <cstring>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>

extern "C" __attribute__((weak)) void
ggml_abort(const char * file, int line, const char * fmt, ...) {
    std::fprintf(stderr, "%s:%d: ", file, line);
    va_list args;
    va_start(args, fmt);
    std::vfprintf(stderr, fmt, args);
    va_end(args);
    std::fputc('\n', stderr);
    std::abort();
}

[[noreturn]] __attribute__((weak)) void
ggml_cuda_error(const char * stmt, const char * func, const char * file,
                int line, const char * msg) {
    std::fprintf(stderr, "HIP error: %s; device statement %s in %s at %s:%d\n",
                 msg, stmt, func, file, line);
    std::abort();
}

static ggml_type to_ggml(light_mmq_type type) {
    switch (type) {
        case LIGHT_MMQ_Q4_K:   return GGML_TYPE_Q4_K;
        case LIGHT_MMQ_Q5_K:   return GGML_TYPE_Q5_K;
        case LIGHT_MMQ_Q6_K:   return GGML_TYPE_Q6_K;
        case LIGHT_MMQ_Q8_0:   return GGML_TYPE_Q8_0;
        case LIGHT_MMQ_Q3_K:   return GGML_TYPE_Q3_K;
        case LIGHT_MMQ_IQ4_NL: return GGML_TYPE_IQ4_NL;
        case LIGHT_MMQ_IQ4_XS: return GGML_TYPE_IQ4_XS;
        default:               return GGML_TYPE_COUNT;
    }
}

static int64_t quant_block_bytes(light_mmq_type type) {
    switch (type) {
        case LIGHT_MMQ_Q4_K:   return 144;
        case LIGHT_MMQ_Q5_K:   return 176;
        case LIGHT_MMQ_Q6_K:   return 210;
        case LIGHT_MMQ_Q8_0:   return 34;
        case LIGHT_MMQ_Q3_K:   return 110;
        case LIGHT_MMQ_IQ4_NL: return 18;
        case LIGHT_MMQ_IQ4_XS: return 136;
        default:               return 0;
    }
}

extern "C" size_t light_mmq_q8_1_bytes(int64_t k, int64_t n) {
    if (k <= 0 || n <= 0 || k % QK8_1_MMQ != 0) return 0;
    return (size_t) n * (size_t) k / QK8_1_MMQ * sizeof(block_q8_1_mmq);
}

extern "C" int light_mmq_pack_q8_1(light_mmq_type type, const float * x, void * packed,
                                     int64_t k, int64_t n, void * stream) {
    const ggml_type gt = to_ggml(type);
    if (gt == GGML_TYPE_COUNT || !x || !packed || light_mmq_q8_1_bytes(k, n) == 0) return -1;
    quantize_mmq_q8_1_cuda(x, nullptr, packed, gt, k, k, k*n, k*n,
                           k, n, 1, 1, (cudaStream_t) light_stream_resolve(stream));
    return (int) cudaGetLastError();
}

extern "C" int light_mmq_pack_q8_1_silu_mul(light_mmq_type type,
        const float * gate, const float * up, void * packed,
        int64_t k, int64_t n, void * stream) {
    const ggml_type gt = to_ggml(type);
    if (gt == GGML_TYPE_COUNT || !gate || !up || !packed ||
        light_mmq_q8_1_bytes(k, n) == 0) return -1;
    quantize_mmq_q8_1_silu_mul_cuda(gate, up, packed, gt, k, n, 0,
        (cudaStream_t) light_stream_resolve(stream));
    return (int) cudaGetLastError();
}

// Eight lanes own the 32 activation values that share one Q8 scale.
// Use the same shuffle tree and FP16 conversions as quantize_mmq_q8_1.
static __device__ char4 quantize_four(float4 x, float &scale) {
    float a = fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
    #pragma unroll
    for (int off=4; off; off>>=1) a=fmaxf(a,__shfl_xor(a,off,32));
    const float inv=127.0f/a;
    scale=1.0f/inv;
    return make_char4(roundf(x.x*inv),roundf(x.y*inv),roundf(x.z*inv),roundf(x.w*inv));
}
template<bool has_sums>
static __global__ void pack_compensated(const float *input, block_q8_1_mmq *packed,
                                       unsigned k, unsigned rows) {
    const unsigned row=blockIdx.x, i=(blockIdx.y*blockDim.x+threadIdx.x)*4;
    if (i>=k) return;
    input+=size_t(row)*k;
    const float4 x=*(const float4 *)(input+i);
    const unsigned group=i%128/32, slot=i%128/4;
    auto &first=packed[size_t(i/128)*2*rows+row];
    auto &second=*(&first+rows);
    float d;
    const char4 q=quantize_four(x,d);
    ((char4 *)first.qs)[slot]=q;
    float sum=0;
    if constexpr (has_sums) {
        d=__half2float(__float2half(d));
        sum=x.x+x.y+x.z+x.w;
        #pragma unroll
        for (int off=4; off; off>>=1) sum+=__shfl_xor(sum,off,32);
    }
    const float4 r=make_float4(x.x-d*q.x,x.y-d*q.y,x.z-d*q.z,x.w-d*q.w);
    float dr;
    ((char4 *)second.qs)[slot]=quantize_four(r,dr);
    if (i%32) return;
    if constexpr (has_sums) {
        float ordered=0;
        #pragma unroll
        for (int j=0;j<32;++j) ordered+=input[i+j];
        const float rounded=__half2float(__float2half(sum));
        first.ds4[group]=make_half2(d,rounded);
        second.ds4[group]=make_half2(dr,ordered-rounded);
    } else {
        first.d4[group]=d;
        second.d4[group]=dr;
    }
}
extern "C" int light_mmq_pack_compensated(light_mmq_type type,const float *x,void *packed,
        uint32_t k,uint32_t rows,void *stream) {
    const auto gt=to_ggml(type);
    if (!x || !packed || !k || k%128 || !rows || gt==GGML_TYPE_COUNT) return -1;
    const dim3 grid(rows,(k+511)/512);
    auto *out=(block_q8_1_mmq *)packed;
    auto hs=(hipStream_t)light_stream_resolve(stream);
    if (type==LIGHT_MMQ_Q4_K || type==LIGHT_MMQ_Q5_K)
        pack_compensated<true><<<grid,128,0,hs>>>(x,out,k,rows);
    else
        pack_compensated<false><<<grid,128,0,hs>>>(x,out,k,rows);
    return (int)hipGetLastError();
}
extern "C" int light_mmq_pack_q8_1_sigmoid_mul(light_mmq_type type,
        const float * value, const float * gate, void * packed,
        int64_t k, int64_t n, void * stream) {
    const ggml_type gt = to_ggml(type);
    if (gt == GGML_TYPE_COUNT || !value || !gate || !packed ||
        light_mmq_q8_1_bytes(k, n) == 0) return -1;
    quantize_mmq_q8_1_silu_mul_cuda(value, gate, packed, gt, k, n, 1,
        (cudaStream_t) light_stream_resolve(stream));
    return (int) cudaGetLastError();
}

struct light_mmq_context {
    light_mmq_launch_context launch;
    bool small_projection = true;
};

extern "C" light_mmq_context * light_mmq_context_create(void) {
    int device = 0;
    hipDeviceProp_t props{};
    if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&props, device) != hipSuccess) return nullptr;
    if (props.warpSize != 32 || std::strncmp(props.gcnArchName, "gfx1201", 7) != 0) return nullptr;
    auto * result = new light_mmq_context{};
    result->launch.cc = GGML_CUDA_CC_RDNA4;
    result->launch.nsm = props.multiProcessorCount;
    result->launch.warp_size = props.warpSize;
    result->launch.smpbo = props.sharedMemPerBlock;
    const char *disable = std::getenv("LIGHT_DISABLE_SMALL_MMQ");
    result->small_projection = !disable || !*disable || *disable == '0';
    return result;
}

extern "C" void light_mmq_context_destroy(light_mmq_context * context) { delete context; }

template<ggml_type Type>
static void launch(const light_mmq_launch_context & ctx, const mmq_args & args, cudaStream_t stream) {
    mul_mat_q_case<Type>(ctx, args, stream);
}

// Each wave owns sixteen weight rows and every activation row. Stage both
// halves of the 256-element K block before using the upstream integer dot and
// scale operations. Adjacent half-tiles hold the primary and residual sums.
template<ggml_type Type>
static __global__ __launch_bounds__(128, 2) void light_mmq_decode_eight(
        const char *weights, const int4 *input, float *output, int blocks, int stride, int columns) {
#ifdef __HIP_DEVICE_COMPILE__
    constexpr auto config = ggml_cuda_mmq_get_config(Type, 16, false);
    static_assert(config.I == 64 && config.nthreads == 128 && config.K_vram == 256);
    constexpr auto load = ggml_cuda_mmq_get_load_tiles<Type, 16, false>();
    constexpr auto dot = ggml_cuda_mmq_get_vec_dot<Type, 16, false>();
    using accumulator = tile<16, 16, int, DATA_LAYOUT_J_MAJOR>;
    constexpr int half_words = 16 * MMQ_TILE_Y_K;
    __shared__ int weight_tile[64 * ggml_cuda_mmq_get_sram_stride(config.sram_layout)];
    __shared__ __align__(16) int activations[2 * half_words];
    const int thread = threadIdx.y * 32 + threadIdx.x;
    const int weight_offset = blockIdx.x * 64 * stride;
    float sum[accumulator::ne]{};
    for (int block = 0; block < blocks; ++block) {
        #pragma unroll
        for (int index = thread; index < 2 * half_words / 4; index += 128)
            reinterpret_cast<int4 *>(activations)[index] = input[block * (2 * half_words / 4) + index];
        load(weights, weight_tile, weight_offset + block, 63, stride);
        __syncthreads();
        dot(weight_tile, activations, sum, 0);
        dot(weight_tile, activations + half_words, sum, MMQ_TILE_NE_K);
        __syncthreads();
    }
    const unsigned row = accumulator::get_j(0);
    #pragma unroll
    for (int i = 0; i < accumulator::ne; ++i) {
        const float correction = __shfl_xor(sum[i], 8, 32);
        const int col = blockIdx.x * 64 + threadIdx.y * 16 + accumulator::get_i(i);
        if (row < 8) output[row * columns + col] = sum[i] + correction;
    }
#endif
}

extern "C" int light_mmq_compensated_eight(light_mmq_type type, const light_mmq_matrix *matrix,
        const void *packed, float *output, void *stream) {
    if (!matrix || !matrix->weights_device || !packed || !output ||
        matrix->m <= 0 || matrix->m % 64 || matrix->k <= 0 || matrix->k % 256) return -1;
    auto hs = (hipStream_t)light_stream_resolve(stream);
    const int64_t block_bytes = quant_block_bytes(type);
    if (!block_bytes || matrix->weight_row_bytes != matrix->k / 256 * block_bytes) return -1;
    const auto run = [&](auto format) {
        light_mmq_decode_eight<decltype(format)::value><<<matrix->m / 64, dim3(32, 4), 0, hs>>>(
            (const char *)matrix->weights_device, (const int4 *)packed, output,
            matrix->k / 256, matrix->weight_row_bytes / block_bytes, matrix->m);
        return (int)hipGetLastError();
    };
    switch (type) {
        case LIGHT_MMQ_Q4_K:   return run(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
        case LIGHT_MMQ_Q5_K:   return run(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});
        case LIGHT_MMQ_Q6_K:   return run(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});
        case LIGHT_MMQ_IQ4_XS: return run(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{});
        default: return -1;
    }
}

// Small control projections have too few tiles for the matrix-core path.
// Compute independent integer dots in parallel, then keep the upstream K
// order and floating-point expression in a short, serial final reduction.
static __global__ void light_mmq_q8_small(float *dst, const block_q8_1_mmq *input,
        const block_q8_0 *weights, int k, int m, int rows) {
    const int group = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row = group / m, col = group % m;
    __shared__ float products[4][160], scales[4][160];
    const int wave = threadIdx.x / 32;
    for (int kb = lane; kb < 160; kb += 32) {
        if (row >= rows) continue;
        const block_q8_0 &w = weights[col * (k / 32) + kb];
        const block_q8_1_mmq &x = input[(kb / 4) * rows + row];
        int dot = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            dot = ggml_cuda_dp4a(*(const int *)(w.qs + j * 4),
                *(const int *)(x.qs + (kb % 4) * 32 + j * 4), dot);
        products[wave][kb] = dot * __half2float(w.d);
        scales[wave][kb] = x.d4[kb % 4];
    }
    __syncthreads();
    if (lane == 0 && row < rows) {
        float sum = 0.0f;
        for (int kb = 0; kb < 160; ++kb) sum = fmaf(products[wave][kb], scales[wave][kb], sum);
        dst[group] = sum;
    }
}

extern "C" int light_mmq_launch_packed(light_mmq_context * context, light_mmq_type type,
                                        const light_mmq_matrix * a, const void * packed,
                                        float * dst, int64_t n, void * stream) {
    if (!context || !a || !a->weights_device || !packed || !dst ||
        a->k <= 0 || a->m <= 0 || n <= 0 || a->k % 256 != 0) return -1;
    const ggml_type gt = to_ggml(type);
    if (gt == GGML_TYPE_COUNT) return -2;
    const int64_t block_bytes = quant_block_bytes(type);
    if (block_bytes == 0 || a->weight_row_bytes % block_bytes != 0) return -3;
    const int64_t weight_row_blocks = a->weight_row_bytes / block_bytes;
    const int64_t packed_row_ints = a->k * (int64_t) sizeof(block_q8_1_mmq) /
                                    (QK8_1_MMQ * (int64_t) sizeof(int));
    const mmq_args args = {
        (const char *) a->weights_device, gt, (const int *) packed,
        nullptr, nullptr, dst, nullptr,
        a->k, a->m, n, weight_row_blocks, n, a->m,
        1, 1, 0, packed_row_ints, 0,
        1, 1, 0, packed_row_ints*n, 0,
        n
    };
    const auto & ctx = context->launch;
    const cudaStream_t hs = (cudaStream_t) light_stream_resolve(stream);
    if (context->small_projection && gt == GGML_TYPE_Q8_0 && a->k == 5120 && a->m <= 64 && n <= 64 &&
        a->weight_row_bytes == a->k / 32 * sizeof(block_q8_0)) {
        light_mmq_q8_small<<<(a->m * n + 3) / 4, 128, 0, hs>>>(
            dst, (const block_q8_1_mmq *)packed, (const block_q8_0 *)a->weights_device,
            (int)a->k, (int)a->m, (int)n);
        return (int)cudaGetLastError();
    }
    switch (gt) {
        case GGML_TYPE_Q4_K:   launch<GGML_TYPE_Q4_K>(ctx, args, hs); break;
        case GGML_TYPE_Q5_K:   launch<GGML_TYPE_Q5_K>(ctx, args, hs); break;
        case GGML_TYPE_Q6_K:   launch<GGML_TYPE_Q6_K>(ctx, args, hs); break;
        case GGML_TYPE_Q8_0:   launch<GGML_TYPE_Q8_0>(ctx, args, hs); break;
        case GGML_TYPE_Q3_K:   launch<GGML_TYPE_Q3_K>(ctx, args, hs); break;
        case GGML_TYPE_IQ4_NL: launch<GGML_TYPE_IQ4_NL>(ctx, args, hs); break;
        case GGML_TYPE_IQ4_XS: launch<GGML_TYPE_IQ4_XS>(ctx, args, hs); break;
        default: return -2;
    }
    return (int) cudaGetLastError();
}

static_assert(sizeof(block_q8_1_mmq) == 144, "llama.cpp Q8_1 MMQ ABI drift");
static_assert(QK8_1_MMQ == 128, "llama.cpp Q8_1 MMQ quantum drift");
