#ifndef LIGHT_KV_CONTROL_H
#define LIGHT_KV_CONTROL_H
#include "light_gpu_budget.h"
#include <hip/hip_runtime.h>
#include <cstring>
#include <json.hpp>

// Read-only adapter identity and budget sampling. Never select a different GPU
// to obtain a more favorable budget. No device allocation is performed here.
inline light_status light_sample_gpu_budget(light_gpu_budget &budget) {
  light_gpu_identity identity{};
  light_gpu_hip_memory memory{};
  int device = 0;
  hipDeviceProp_t properties{};
  hipError_t error = hipGetDevice(&device);
  if (error == hipSuccess) error = hipGetDeviceProperties(&properties, device);
  if (error == hipSuccess) {
    std::memcpy(identity.luid, properties.luid, sizeof(identity.luid));
    identity.node_mask = properties.luidDeviceNodeMask;
    identity.valid = 1;
  }
  size_t available = 0, total = 0;
  if (error == hipSuccess) error = hipMemGetInfo(&available, &total);
  memory.free_bytes = available;
  memory.total_bytes = total;
  memory.error = static_cast<int32_t>(error);
  memory.valid = error == hipSuccess;
  return light_gpu_budget_query(&identity, &memory, &budget);
}

inline nlohmann::json light_budget_json(const light_gpu_budget &budget) {
  return {{"local_budget_bytes", budget.local_budget_bytes},
          {"local_usage_bytes", budget.local_usage_bytes},
          {"nonlocal_usage_bytes", budget.nonlocal_usage_bytes},
          {"dedicated_bytes", budget.dedicated_bytes},
          {"hip_free_bytes", budget.hip.free_bytes},
          {"hip_total_bytes", budget.hip.total_bytes},
          {"hip_error", budget.hip.error},
          {"adapter_matched", bool(budget.adapter_matched)},
          {"local_valid", bool(budget.local_valid)},
          {"nonlocal_valid", bool(budget.nonlocal_valid)},
          {"verified_node_count", budget.verified_node_count},
          {"inferred_node_mask", bool(budget.inferred_node_mask)},
          {"query_error", budget.query_error}};
}
#endif
