#include "light_vision.h"
#include "light_vision_cache.h"
#include "light_vision_warmup.h"
#include "clip-impl.h"
#include "clip.h"
#include "mtmd-image.h"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <string>
#include <vector>
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_GIF
#define STBI_NO_BMP
#define STBI_NO_PSD
#define STBI_NO_TGA
#define STBI_NO_HDR
#define STBI_NO_PIC
#define STBI_NO_PNM
#include "stb_image.h"

namespace {
using clock_type = std::chrono::steady_clock;
uint64_t elapsed_ns(clock_type::time_point begin) {
  return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
             clock_type::now() - begin)
      .count();
}
struct state {
  clip_ctx *clip = nullptr;
  std::unique_ptr<mtmd_image_preprocessor_dyn_size> preprocessor;
  light_vision_cache cache;
  uint32_t min_visual_tokens = 0, max_visual_tokens = 0;
  explicit state(uint64_t bytes) : cache(bytes) {}
};
uint64_t cache_capacity() {
  const char *value=std::getenv("LIGHT_VISION_CACHE_MB");
  if(!value) return 256ull*1024*1024;
  char *end=nullptr;errno=0;
  const unsigned long long mb=std::strtoull(value,&end,10);
  if(errno || end==value || *end || mb>4096) {
    std::fprintf(stderr,"light_vision_cache invalid LIGHT_VISION_CACHE_MB; using 256 MiB\n");
    return 256ull*1024*1024;
  }
  return mb*1024*1024;
}
bool supported_magic(const uint8_t *data, uint64_t size) {
  static const uint8_t png[] = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};
  return (size >= sizeof(png) && !std::memcmp(data, png, sizeof(png))) ||
         (size >= 3u && data[0] == 0xffu && data[1] == 0xd8u &&
          data[2] == 0xffu);
}
void configure_rocblas() {
#ifdef _WIN32
  char *value = nullptr;
  size_t length = 0u;
  if (_dupenv_s(&value, &length, "ROCBLAS_USE_HIPBLASLT") == 0 && !value)
    (void)_putenv_s("ROCBLAS_USE_HIPBLASLT", "0");
  std::free(value);
#else
  if (!std::getenv("ROCBLAS_USE_HIPBLASLT"))
    (void)setenv("ROCBLAS_USE_HIPBLASLT", "0", 0);
#endif
}

light_status warmup_encoder(state &x, const light_vision_limits &limits,
                            uint64_t &duration, uint32_t &completed,
                            uint32_t &max_tokens) {
  const clip_hparams *hp = clip_get_hparams(x.clip);
  if (!hp || hp->patch_size <= 0 || hp->n_merge != 2)
    return LIGHT_ERR_UNSUPPORTED;
  light_vision_warmup_shape shapes[3]{};
  uint32_t count = 0;
  const light_status planned = light_vision_plan_warmup(
      &limits, (uint32_t)hp->patch_size, (uint32_t)hp->n_merge, shapes, &count);
  if (planned != LIGHT_OK) return planned;
  const auto begin = clock_type::now();
  for (uint32_t i = 0; i < count; ++i) {
    const auto &shape = shapes[i];
    clip_image_f32 image;
    // Zero-initialized normalized pixels. This executes the actual graph and
    // output readback; CLIP's warmup flag only reserves graph tensor storage.
    image.set_size({(int)shape.width, (int)shape.height}, false, false);
    const int tokens = clip_n_output_tokens(x.clip, &image);
    if (tokens <= 0 || (uint32_t)tokens != shape.visual_tokens)
      return LIGHT_ERR_FORMAT;
    const uint64_t elements = (uint64_t)tokens * LIGHT_VISION_EMBEDDING_DIM;
    if (elements > std::numeric_limits<size_t>::max() / sizeof(float))
      return LIGHT_ERR_NOMEM;
    std::vector<float> embeddings((size_t)elements);
    const auto shape_begin = clock_type::now();
    if (!clip_image_encode(x.clip, (int)limits.threads, &image, embeddings))
      return LIGHT_ERR_IO;
    if (embeddings.size() != elements) return LIGHT_ERR_FORMAT;
    for (float value : embeddings)
      if (!std::isfinite(value)) return LIGHT_ERR_SAFETY;
    ++completed;
    if ((uint32_t)tokens > max_tokens) max_tokens = (uint32_t)tokens;
    std::fprintf(stderr,
        "light_vision_startup_warmup shape=%u width=%u height=%u tokens=%u duration_ns=%llu input=normalized_zero status=ok\n",
        i, shape.width, shape.height, (uint32_t)tokens,
        (unsigned long long)elapsed_ns(shape_begin));
  }
  duration = elapsed_ns(begin);
  return LIGHT_OK;
}
} // namespace

extern "C" void light_vision_limits_default(light_vision_limits *l) {
  if (l)
    *l = {8192u, 8192u, 33554432ull, 1024u, 4096u, 4u};
}
extern "C" void light_vision_init(light_vision *v) {
  if (v) {
    std::memset(v, 0, sizeof(*v));
    light_vision_limits_default(&v->limits);
  }
}
extern "C" light_status light_vision_load(light_vision *v, const char *path,
                                            const light_vision_limits *limits) {
  if (!v || !path || !*path || v->internal)
    return LIGHT_ERR_ARGUMENT;
  light_vision_limits l{};
  light_vision_limits_default(&l);
  if (limits)
    l = *limits;
  if (!l.max_width || !l.max_height || !l.max_pixels || !l.threads ||
      !l.max_visual_tokens || l.min_visual_tokens > l.max_visual_tokens ||
      l.max_visual_tokens > INT_MAX || l.threads > INT_MAX ||
      std::strlen(path) >= sizeof(v->artifact))
    return LIGHT_ERR_ARGUMENT;
  configure_rocblas();
  clip_context_params p{};
  p.use_gpu = true;
  p.device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
  p.flash_attn_type = CLIP_FLASH_ATTN_TYPE_ENABLED;
  p.image_min_tokens = (int)l.min_visual_tokens;
  p.image_max_tokens = (int)l.max_visual_tokens;
  p.warmup = false;
  clip_init_result loaded = clip_init(path, p);
  if (!loaded.ctx_v || loaded.ctx_a || loaded.ctx_gen_a) {
    clip_free(loaded.ctx_v);
    clip_free(loaded.ctx_a);
    clip_free(loaded.ctx_gen_a);
    return LIGHT_ERR_FORMAT;
  }
  if (!clip_has_vision_encoder(loaded.ctx_v) ||
      clip_n_mmproj_embd(loaded.ctx_v) != LIGHT_VISION_EMBEDDING_DIM ||
      clip_get_projector_type(loaded.ctx_v) != PROJECTOR_TYPE_QWEN3VL) {
    clip_free(loaded.ctx_v);
    return LIGHT_ERR_FORMAT;
  }
  std::unique_ptr<state> x(new (std::nothrow) state(cache_capacity()));
  if (!x) {
    clip_free(loaded.ctx_v);
    return LIGHT_ERR_NOMEM;
  }
  x->clip = loaded.ctx_v;
  x->min_visual_tokens = l.min_visual_tokens;
  x->max_visual_tokens = l.max_visual_tokens;
  try {
    x->preprocessor =
        std::make_unique<mtmd_image_preprocessor_dyn_size>(x->clip);
  } catch (...) {
    clip_free(x->clip);
    return LIGHT_ERR_NOMEM;
  }
  uint64_t warmup_ns = 0;
  uint32_t warmup_shapes = 0, warmup_tokens = 0;
  light_status warmed = LIGHT_OK;
  try {
    warmed = warmup_encoder(*x, l, warmup_ns, warmup_shapes, warmup_tokens);
  } catch (const std::bad_alloc &) {
    warmed = LIGHT_ERR_NOMEM;
  } catch (...) {
    warmed = LIGHT_ERR_IO;
  }
  if (warmed != LIGHT_OK) {
    std::fprintf(stderr, "light_vision_startup_warmup status=%d completed_shapes=%u\n",
                 (int)warmed, warmup_shapes);
    clip_free(x->clip);
    return warmed;
  }
  uint64_t device = 0u, host = 0u;
  for (const auto &entry : clip_get_mem_usage(x->clip)) {
    if (ggml_backend_dev_type(entry.first) == GGML_BACKEND_DEVICE_TYPE_GPU)
      device += entry.second;
    else
      host += entry.second;
  }
  v->cache=x->cache.stats();
  std::fprintf(stderr,"light_vision_cache capacity_bytes=%llu\n",
               (unsigned long long)v->cache.capacity_bytes);
  v->internal = x.release();
  v->limits = l;
  v->device_bytes = device;
  v->host_bytes = host;
  v->startup_warmup_ns = warmup_ns;
  v->startup_warmup_shapes = warmup_shapes;
  v->startup_warmup_max_tokens = warmup_tokens;
  std::memcpy(v->artifact, path, std::strlen(path) + 1u);
  return LIGHT_OK;
}
extern "C" void light_vision_free(light_vision *v) {
  if (!v)
    return;
  state *x = static_cast<state *>(v->internal);
  if (x) {
    clip_free(x->clip);
    delete x;
  }
  light_vision_init(v);
}
extern "C" light_status light_vision_encode(light_vision *v,
                                              const uint8_t *bytes,
                                              uint64_t byte_count,
                                              light_vision_result *out) {
  if (!v || !v->internal || !bytes || !byte_count || !out ||
      byte_count > (uint64_t)std::numeric_limits<int>::max() ||
      !supported_magic(bytes, byte_count))
    return LIGHT_ERR_ARGUMENT;
  std::memset(out, 0, sizeof(*out));
  state *x = static_cast<state *>(v->internal);
  const auto lookup_begin=clock_type::now();
  // These parameters configure the projector's preprocessor at load time.
  if(v->limits.min_visual_tokens!=x->min_visual_tokens ||
     v->limits.max_visual_tokens!=x->max_visual_tokens) return LIGHT_ERR_ARGUMENT;
  bool hit=false;
  const light_status lookup=x->cache.lookup(bytes,(size_t)byte_count,v->limits,out,hit);
  out->cache_lookup_ns=elapsed_ns(lookup_begin);
  v->cache=x->cache.stats();
  if(lookup!=LIGHT_OK) return lookup;
  if(hit) {
    out->device_bytes=v->device_bytes;
    return LIGHT_OK;
  }
  int width = 0, height = 0, channels = 0;
  if (!stbi_info_from_memory(bytes, (int)byte_count, &width, &height,
                             &channels) ||
      width <= 0 || height <= 0 || (uint32_t)width > v->limits.max_width ||
      (uint32_t)height > v->limits.max_height ||
      (uint64_t)width * (uint64_t)height > v->limits.max_pixels)
    return LIGHT_ERR_FORMAT;
  auto decode_begin = clock_type::now();
  unsigned char *rgb =
      stbi_load_from_memory(bytes, (int)byte_count, &width, &height, &channels,
                            3);
  out->decode_ns = elapsed_ns(decode_begin);
  if (!rgb)
    return LIGHT_ERR_FORMAT;
  clip_image_u8 image;
  image.set_size({width, height}, false);
  std::vector<uint8_t> owned(rgb, rgb + (uint64_t)width * height * 3u);
  stbi_image_free(rgb);
  image.cpy_buf(owned);
  owned.clear();
  owned.shrink_to_fit();
  mtmd_image_preproc_out prepared;
  auto preprocess_begin = clock_type::now();
  try {
    prepared = x->preprocessor->preprocess(image);
  } catch (...) {
    return LIGHT_ERR_FORMAT;
  }
  out->preprocess_ns = elapsed_ns(preprocess_begin);
  if (prepared.entries.size() != 1u)
    return LIGHT_ERR_FORMAT;
  const int nx = clip_n_output_tokens_x(x->clip, &prepared.entries[0]);
  const int ny = clip_n_output_tokens_y(x->clip, &prepared.entries[0]);
  const int count = clip_n_output_tokens(x->clip, &prepared.entries[0]);
  if (nx <= 0 || ny <= 0 || count <= 0 ||
      (uint32_t)count > v->limits.max_visual_tokens || nx * ny != count)
    return LIGHT_ERR_FORMAT;
  const uint64_t elements = (uint64_t)count * LIGHT_VISION_EMBEDDING_DIM;
  if (elements > std::numeric_limits<size_t>::max() / sizeof(float))
    return LIGHT_ERR_NOMEM;
  std::vector<float> embeddings((size_t)elements);
  auto encode_begin = clock_type::now();
  if (!clip_image_encode(x->clip, (int)v->limits.threads,
                         &prepared.entries[0], embeddings))
    return LIGHT_ERR_IO;
  out->encode_ns = elapsed_ns(encode_begin);
  uint64_t device = 0u, host = 0u;
  for (const auto &entry : clip_get_mem_usage(x->clip)) {
    if (ggml_backend_dev_type(entry.first) == GGML_BACKEND_DEVICE_TYPE_GPU)
      device += entry.second;
    else
      host += entry.second;
  }
  v->device_bytes = device;
  v->host_bytes = host;
  if (embeddings.size() != elements)
    return LIGHT_ERR_FORMAT;
  out->embeddings = static_cast<float *>(std::malloc(elements * sizeof(float)));
  if (!out->embeddings)
    return LIGHT_ERR_NOMEM;
  std::memcpy(out->embeddings, embeddings.data(), elements * sizeof(float));
  out->visual_tokens = (uint32_t)count;
  out->grid_width = (uint32_t)nx;
  out->grid_height = (uint32_t)ny;
  out->source_width = (uint32_t)width;
  out->source_height = (uint32_t)height;
  out->host_bytes = elements * sizeof(float);
  out->device_bytes = v->device_bytes;
  x->cache.insert(bytes,(size_t)byte_count,v->limits,*out);
  v->cache=x->cache.stats();
  return LIGHT_OK;
}
extern "C" void light_vision_result_free(light_vision_result *r) {
  if (r) {
    std::free(r->embeddings);
    std::memset(r, 0, sizeof(*r));
  }
}
