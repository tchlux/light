#pragma once
#include "light_server.h"
#include "light_stream.h"
#include <hip/hip_runtime.h>

namespace light::prefill {
struct private_state {
  light_runtime_row_state_slice recurrent{};
  light_runtime_q8kv_sequence kv{};

  light_status bind(const light_runtime &runtime, const light_server_request &request) {
    if (request.shared_tokens) return LIGHT_ERR_ARGUMENT;
    const auto &d = request.descriptor;
    const auto status = light_runtime_bind_row_state(&runtime, request.recurrent_slot, &recurrent);
    return status == LIGHT_OK
        ? light_runtime_bind_q8kv_sequence(&runtime, d.request_id, d.kv_base, d.reserved_tokens, &kv)
        : status;
  }
};

// Copy the used prefix of every head. Reservations can have different pitches.
inline light_status copy(const private_state &src, const private_state &dst, uint32_t tokens) {
  if (!tokens || tokens > src.kv.context_capacity || tokens > dst.kv.context_capacity ||
      !src.recurrent.bytes || src.recurrent.bytes != dst.recurrent.bytes ||
      !src.kv.address || !dst.kv.address || !src.recurrent.address || !dst.recurrent.address ||
      src.recurrent.row == dst.recurrent.row ||
      (uint64_t(src.kv.base_token) < uint64_t(dst.kv.base_token) + dst.kv.context_capacity &&
       uint64_t(dst.kv.base_token) < uint64_t(src.kv.base_token) + src.kv.context_capacity))
    return LIGHT_ERR_ARGUMENT;
  constexpr size_t head_bytes = 256 * sizeof(uint16_t);
  constexpr size_t heads = LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN / head_bytes;
  auto stream = static_cast<hipStream_t>(light_stream_resolve(nullptr));
  auto status = hipMemcpy2DAsync(dst.kv.address, dst.kv.context_capacity * head_bytes,
      src.kv.address, src.kv.context_capacity * head_bytes, tokens * head_bytes, heads,
      hipMemcpyDeviceToDevice, stream);
  if (status == hipSuccess)
    status = hipMemcpyAsync(dst.recurrent.address, src.recurrent.address, src.recurrent.bytes,
                            hipMemcpyDeviceToDevice, stream);
  const auto drained = hipStreamSynchronize(stream);
  return status == hipSuccess && drained == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}
}
