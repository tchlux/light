#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(_MSC_VER) && !defined(__clang__)
#  define LIGHT_MMQ_API __declspec(dllexport)
#else
#  define LIGHT_MMQ_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef enum light_mmq_type {
    LIGHT_MMQ_Q4_K   = 12,
    LIGHT_MMQ_Q5_K   = 13,
    LIGHT_MMQ_Q6_K   = 14,
    LIGHT_MMQ_Q8_0   = 8,
    LIGHT_MMQ_Q3_K   = 11,
    LIGHT_MMQ_IQ4_NL = 20,
    LIGHT_MMQ_IQ4_XS = 23,
} light_mmq_type;

typedef struct light_mmq_matrix {
    const void * weights_device; /* GGUF/ggml quant blocks, row-major. */
    int64_t k;                   /* Logical columns. Must be a multiple of 256. */
    int64_t m;                   /* Weight rows / output columns. */
    int64_t weight_row_bytes;    /* Byte stride between weight rows. */
} light_mmq_matrix;

typedef struct light_mmq_context light_mmq_context;

/* Eight primary and eight residual rows packed together for RDNA4 WMMA. */
LIGHT_MMQ_API int light_mmq_compensated_eight(light_mmq_type type,
    const light_mmq_matrix *matrix, const void *packed, float *output, void *stream);

/* Queries the current HIP device and validates the gfx1201/RDNA4 contract. */
LIGHT_MMQ_API light_mmq_context * light_mmq_context_create(void);
LIGHT_MMQ_API void light_mmq_context_destroy(light_mmq_context * context);

/* Exact bytes required for n float activation rows after llama.cpp MMQ packing. */
LIGHT_MMQ_API size_t light_mmq_q8_1_bytes(int64_t k, int64_t n);

/* Packs device-resident F32 [n,k] using llama.cpp's exact block_q8_1_mmq layout. */
LIGHT_MMQ_API int light_mmq_pack_q8_1(
    light_mmq_type type, const float * x_device, void * packed_device,
    int64_t k, int64_t n, void * hip_stream);
/* Pack primary and residual activations directly as [K/128, 2*n] blocks. */
LIGHT_MMQ_API int light_mmq_pack_compensated(light_mmq_type type, const float *x,
    void *packed, uint32_t k, uint32_t rows, void *stream);
LIGHT_MMQ_API int light_mmq_pack_q8_1_silu_mul(
    light_mmq_type type, const float * gate_device, const float * up_device,
    void * packed_device, int64_t k, int64_t n, void * hip_stream);
LIGHT_MMQ_API int light_mmq_pack_q8_1_sigmoid_mul(
    light_mmq_type type, const float * value_device, const float * gate_device,
    void * packed_device, int64_t k, int64_t n, void * hip_stream);

/*
 * Launches llama.cpp's exact MMQ kernel on prepacked activations.
 * context contains only queried HIP device properties. Selected RDNA4 cases do
 * not use stream-K and therefore need no scratch allocator or ggml context.
 * dst_device is F32 [n,m]. No IDs/MoE/broadcast are used by this narrow ABI.
 */
LIGHT_MMQ_API int light_mmq_launch_packed(
    light_mmq_context * context, light_mmq_type type,
    const light_mmq_matrix * matrix, const void * packed_device,
    float * dst_device, int64_t n, void * hip_stream);

#ifdef __cplusplus
}
#endif
