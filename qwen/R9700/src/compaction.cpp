#include "light_compaction.h"
#include "light_runtime.h"
#include <algorithm>
#include <hip/hip_runtime.h>

namespace {
// hipMemcpy does not guarantee memmove semantics for overlapping ranges.
light_status move_bytes(light_gpu_compactor &c, uint64_t to, uint64_t from, uint64_t bytes) {
  if (to == from || !bytes) return LIGHT_OK;
  auto *arena = static_cast<unsigned char *>(c.kv_arena);
  auto stream = static_cast<hipStream_t>(c.stream);
  auto copy = [&](void *dst, const void *src, uint64_t count) {
    return hipMemcpyAsync(dst, src, count, hipMemcpyDeviceToDevice, stream) == hipSuccess;
  };
  if (to + bytes <= from || from + bytes <= to)
    return copy(arena + to, arena + from, bytes) ? LIGHT_OK : LIGHT_ERR_IO;
  for (uint64_t done = 0; done < bytes;) {
    const uint64_t chunk = std::min(c.scratch_bytes, bytes - done);
    const auto offset = to < from ? done : bytes - done - chunk;
    if (!copy(c.scratch, arena + from + offset, chunk) ||
        !copy(arena + to + offset, c.scratch, chunk)) return LIGHT_ERR_IO;
    done += chunk;
  }
  return LIGHT_OK;
}
}

extern "C" light_status light_gpu_relayout_context(void *user, uint32_t new_base, uint32_t new_stride,
                                                   uint32_t old_base, uint32_t old_stride, uint32_t used) {
  auto *c = static_cast<light_gpu_compactor *>(user);
  if (!c || !c->kv_arena || !c->scratch || !c->scratch_bytes || !old_stride ||
      new_stride < old_stride || used > old_stride ||
      c->capacity_tokens > LIGHT_RUNTIME_KV_ARENA_TOKENS ||
      uint64_t(new_base) + new_stride > c->capacity_tokens ||
      uint64_t(old_base) + old_stride > c->capacity_tokens) return LIGHT_ERR_ARGUMENT;
  constexpr uint64_t unit = LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN;
  constexpr uint64_t head_bytes = 256u * sizeof(uint16_t), heads = unit / head_bytes;
  const uint64_t src = old_base * unit, dst = new_base * unit;
  auto stream = static_cast<hipStream_t>(c->stream);
  light_status status = LIGHT_OK;
  if (old_stride == new_stride && used == old_stride) {
    status = move_bytes(*c, dst, src, used * unit);
  } else {
    // Expansion can move early heads left and late heads right in the same
    // allocation. Copy each group from the outside toward the crossing point.
    for (bool right : {false, true}) {
      for (uint32_t i = 0; i < heads && status == LIGHT_OK; ++i) {
        const auto h = right ? heads - 1 - i : i;
        const auto from = src + h * old_stride * head_bytes;
        const auto to = dst + h * new_stride * head_bytes;
        if ((to > from) == right && to != from) {
          status = move_bytes(*c, to, from, used * head_bytes);
        }
      }
    }
  }
  if (hipStreamSynchronize(stream) != hipSuccess) return LIGHT_ERR_IO;
  return status;
}

extern "C" light_status light_gpu_move_context(void *user, uint32_t dst, uint32_t src, uint32_t tokens) {
  return light_gpu_relayout_context(user, dst, tokens, src, tokens, tokens);
}
