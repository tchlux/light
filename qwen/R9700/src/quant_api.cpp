#include "light_quant.h"
#include "light_stream.h"
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <cstdlib>
extern "C" __global__ void light_quant_matmul_kernel(float *, const float *,
                                                     const unsigned char *,
                                                     uint32_t, uint32_t,
                                                     uint32_t, uint32_t);
extern "C" __global__ void light_quant_matvec_kernel(float *, const float *,
                                                       const unsigned char *,
                                                       uint32_t, uint32_t,
                                                       uint32_t, uint32_t);
extern "C" light_status light_quant_matvec_typed_launch(
    float *, const float *, const unsigned char *, uint32_t, uint32_t,
    uint32_t, uint32_t, void *);
extern "C" light_status light_quant_m512_f32_typed_launch(
    float *, const float *, const unsigned char *, uint32_t, uint32_t,
    uint32_t, void *);
extern "C" light_status light_quant_m512_f32_tile8_launch(
    float *, const float *, const unsigned char *, uint32_t, uint32_t,
    uint32_t, void *);
extern "C" light_status light_quant_m512_f32_tile16_launch(
    float *, const float *, const unsigned char *, uint32_t, uint32_t,
    uint32_t, uint32_t, void *);
extern "C" light_status light_quant_m512_f32_tile16r32_launch(
    float *, const float *, const unsigned char *, uint32_t, uint32_t,
    uint32_t, void *);
extern "C" light_status light_quant_m512_f32_tile32_launch(
    float *, const float *, const unsigned char *, uint32_t, uint32_t,
    uint32_t, void *);
extern "C" __global__ void light_quant_gather_kernel(float *, const uint32_t *,
                                                     const unsigned char *,
                                                     uint32_t, uint32_t,
                                                     uint32_t, uint32_t);
namespace {
bool supported(uint32_t t) {
  return t == 0u || t == 8u || t == 11u || t == 12u || t == 13u || t == 14u ||
         t == 20u || t == 21u || t == 23u;
}
bool tile8_requested() {
#ifdef _WIN32
  char *value = nullptr; size_t bytes = 0;
  const bool enabled = _dupenv_s(&value, &bytes, "LIGHT_F32_TILE8") == 0 &&
                       value && bytes > 1u;
  std::free(value); return enabled;
#else
  return std::getenv("LIGHT_F32_TILE8") != nullptr;
#endif
}
bool tile16_requested() {
#ifdef _WIN32
  char *value = nullptr; size_t bytes = 0;
  const bool enabled = _dupenv_s(&value, &bytes, "LIGHT_F32_TILE16") == 0 &&
                       value && bytes > 1u;
  std::free(value); return enabled;
#else
  return std::getenv("LIGHT_F32_TILE16") != nullptr;
#endif
}
bool tile16r32_requested() {
#ifdef _WIN32
  char *value = nullptr; size_t bytes = 0;
  const bool enabled = _dupenv_s(&value, &bytes, "LIGHT_F32_TILE16R32") == 0 &&
                       value && bytes > 1u;
  std::free(value); return enabled;
#else
  return std::getenv("LIGHT_F32_TILE16R32") != nullptr;
#endif
}
bool tile32_requested() {
#ifdef _WIN32
  char *value = nullptr; size_t bytes = 0;
  const bool enabled = _dupenv_s(&value, &bytes, "LIGHT_F32_TILE32") == 0 &&
                       value && bytes > 1u;
  std::free(value); return enabled;
#else
  return std::getenv("LIGHT_F32_TILE32") != nullptr;
#endif
}
} // namespace
// Input and output cover 512 rows. Only complete tiles that overlap a live
// row need execution. Keep the selected diagnostic kernel when overridden.
extern "C" light_status light_quant_matmul_padded_tail(float *out, const float *x,
    const void *w, uint32_t type, uint32_t live_rows, uint32_t n, uint32_t k, void *stream) {
  if (!live_rows || live_rows > 512u) return LIGHT_ERR_ARGUMENT;
  if (!tile16r32_requested() && !tile32_requested() && (tile16_requested() || !tile8_requested()))
    return light_quant_m512_f32_tile16_launch(out, x, (const unsigned char *)w,
                                               type, n, k, live_rows, stream);
  return light_quant_matmul_f32(out, x, w, type, 512u, n, k, stream);
}
extern "C" light_status light_quant_matmul_f32(float *out, const float *x,
                                               const void *w, uint32_t type,
                                               uint32_t m, uint32_t n,
                                               uint32_t k, void *stream) {
  if (!out || !x || !w || !supported(type) || !m || m > 512u || !n || !k ||
      (type != 0u && type != 8u && type != 20u && k % 256u))
    return LIGHT_ERR_ARGUMENT;
  void *args[] = {&out, &x, &w, &type, &m, &n, &k};
  if (m == 512u && tile16r32_requested())
    return light_quant_m512_f32_tile16r32_launch(
        out, x, (const unsigned char *)w, type, n, k, stream);
  if (m == 512u && !(n & 31u) && tile32_requested())
    return light_quant_m512_f32_tile32_launch(
        out, x, (const unsigned char *)w, type, n, k, stream);
  if (m == 512u && (tile16_requested() || !tile8_requested()))
    return light_quant_m512_f32_tile16_launch(
        out, x, (const unsigned char *)w, type, n, k, m, stream);
  if (m == 512u && tile8_requested())
    return light_quant_m512_f32_tile8_launch(
        out, x, (const unsigned char *)w, type, n, k, stream);
  if (m == 512u)
    return light_quant_m512_f32_typed_launch(
        out, x, (const unsigned char *)w, type, n, k, stream);
  if (m == 1u || m == 2u || m == 4u || m == 8u)
    return light_quant_matvec_typed_launch(
        out, x, (const unsigned char *)w, type, m, n, k, stream);
  const void *kernel = m <= 8u ? (const void *)light_quant_matvec_kernel
                               : (const void *)light_quant_matmul_kernel;
  const dim3 grid = m <= 8u ? dim3((n + 7u) / 8u)
                            : dim3(n, (m + 7u) / 8u);
  hipError_t e = hipLaunchKernel(kernel, grid, dim3(256), args, 0,
                                 (hipStream_t)light_stream_resolve(stream));
  return e == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}
extern "C" light_status
light_quant_gather_f32(float *out, const uint32_t *tokens, const void *w,
                       uint32_t type, uint32_t m, uint32_t width,
                       uint32_t vocabulary, void *stream) {
  if (!out || !tokens || !w || !supported(type) || !m ||
      m > (width == 256u ? 1025u : 512u) ||
      (width != 5120u && width != 256u) || vocabulary != 248320u)
    return LIGHT_ERR_ARGUMENT;
  void *args[] = {&out, &tokens, &w, &type, &m, &width, &vocabulary};
  hipError_t e = hipLaunchKernel((const void *)light_quant_gather_kernel,
                                 dim3((width + 255u) / 256u, m), dim3(256),
                                 args, 0, (hipStream_t)light_stream_resolve(stream));
  return e == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}
