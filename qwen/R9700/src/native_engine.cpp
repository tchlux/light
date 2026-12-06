#include "light_native.h"
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {
using clock_type = std::chrono::steady_clock;
double ms(clock_type::time_point a, clock_type::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}
}

extern "C" void light_native_model_init(light_native_model *model) {
  if (!model) return;
  std::memset(model, 0, sizeof(*model));
  light_gguf_inventory_init(&model->inventory);
  light_model_plan_reset(&model->plan);
  light_tokenizer_init(&model->tokenizer);
  light_runtime_init(&model->runtime);
}

extern "C" void light_native_model_free(light_native_model *model) {
  if (!model) return;
  if (model->device_kv) {
    const hipError_t ignored = hipFree(model->device_kv);
    (void)ignored;
  }
  if (model->device_arena) {
    const hipError_t ignored = hipFree(model->device_arena);
    (void)ignored;
  }
#if defined(_WIN32)
  if (model->host_mapping_base) UnmapViewOfFile(model->host_mapping_base);
  if (model->host_mapping_handle)
    CloseHandle((HANDLE)model->host_mapping_handle);
  if (model->host_file_handle)
    CloseHandle((HANDLE)model->host_file_handle);
#else
  std::free(model->host_weights);
#endif
  light_tokenizer_free(&model->tokenizer);
  light_gguf_inventory_free(&model->inventory);
  light_native_model_init(model);
}

extern "C" light_status light_native_model_load(light_native_model *model,
                                                  const char *path) {
  return light_native_model_load_with_kv_capacity(model, path, (uint32_t)LIGHT_RUNTIME_KV_ARENA_TOKENS);
}
extern "C" light_status light_native_model_load_with_kv_capacity(light_native_model *model,
    const char *path, uint32_t capacity_tokens) {
  if (!model || !path || model->loaded || model->device_arena || model->device_kv ||
      capacity_tokens < LIGHT_RUNTIME_PREFILL_ROWS ||
      capacity_tokens > LIGHT_RUNTIME_KV_ARENA_TOKENS || capacity_tokens % 256u)
    return LIGHT_ERR_ARGUMENT;
  light_status status = light_gguf_inventory_load(&model->inventory, path, 1);
  if (status != LIGHT_OK) return status;
  status = light_model_plan_compile(&model->plan, &model->inventory);
  if (status != LIGHT_OK) return status;
  status = light_tokenizer_load(&model->tokenizer, path);
  if (status != LIGHT_OK) return status;
#if defined(_WIN32)
  model->weight_bytes = model->inventory.file_bytes - model->inventory.data_offset;
  const auto read_begin = clock_type::now();
  HANDLE file = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (file == INVALID_HANDLE_VALUE) return LIGHT_ERR_IO;
  model->host_file_handle = file;
  HANDLE mapping = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!mapping) {
    light_native_model_free(model);
    return LIGHT_ERR_IO;
  }
  model->host_mapping_handle = mapping;
  void *mapping_base = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
  if (!mapping_base) {
    light_native_model_free(model);
    return LIGHT_ERR_IO;
  }
  model->host_mapping_base = mapping_base;
  model->host_weights = static_cast<unsigned char *>(mapping_base) +
                        model->inventory.data_offset;
  model->read_ms = ms(read_begin, clock_type::now());
#else
  FILE *file = nullptr;
  file = std::fopen(path, "rb");
  if (!file) return LIGHT_ERR_IO;
  if (fseek(file, (long)model->inventory.data_offset, SEEK_SET) != 0) {
    std::fclose(file);
    return LIGHT_ERR_IO;
  }
  model->weight_bytes = model->inventory.file_bytes - model->inventory.data_offset;
  auto read_begin = clock_type::now();
  model->host_weights = std::malloc((size_t)model->weight_bytes);
  if (!model->host_weights) {
    std::fclose(file);
    return LIGHT_ERR_NOMEM;
  }
  if (std::fread(model->host_weights, 1, (size_t)model->weight_bytes, file) !=
      (size_t)model->weight_bytes) {
    std::fclose(file);
    light_native_model_free(model);
    return LIGHT_ERR_IO;
  }
  std::fclose(file);
  model->read_ms = ms(read_begin, clock_type::now());
#endif
  light_runtime_sizes sizes;
  light_runtime_plan runtime_plan;
  light_runtime_sizes_default(&sizes);
  sizes.weights_bytes = model->weight_bytes;
  sizes.q8_kv_bytes = (uint64_t)capacity_tokens * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN;
  status = light_runtime_plan_compile_external_kv(&runtime_plan, &model->plan,
                                      model->inventory.tensor_count, &sizes);
  if (status != LIGHT_OK) {
    light_native_model_free(model);
    return status;
  }
  if (hipMalloc(&model->device_arena, (size_t)runtime_plan.total_bytes) != hipSuccess) {
    light_native_model_free(model);
    return LIGHT_ERR_NOMEM;
  }
  model->device_arena_bytes = runtime_plan.total_bytes;
  if (hipMalloc(&model->device_kv, (size_t)sizes.q8_kv_bytes) != hipSuccess) {
    light_native_model_free(model);
    return LIGHT_ERR_NOMEM;
  }
  model->device_kv_bytes = sizes.q8_kv_bytes;
  status = light_runtime_bind_external_kv(&model->runtime, &runtime_plan, model->device_arena,
      model->device_arena_bytes, model->device_kv, model->device_kv_bytes);
  if (status != LIGHT_OK) {
    light_native_model_free(model);
    return status;
  }
  model->device_weights = model->runtime.plan.region[LIGHT_RUNTIME_REGION_WEIGHTS].address;
  hipEvent_t begin = nullptr, end = nullptr;
  const auto upload_begin = clock_type::now();
  if (hipEventCreate(&begin) != hipSuccess || hipEventCreate(&end) != hipSuccess ||
      hipEventRecord(begin, nullptr) != hipSuccess ||
      hipMemcpyAsync(model->device_weights, model->host_weights,
                     (size_t)model->weight_bytes, hipMemcpyHostToDevice, nullptr) !=
          hipSuccess || hipEventRecord(end, nullptr) != hipSuccess ||
      hipEventSynchronize(end) != hipSuccess) {
    if (begin) {
      const hipError_t ignored = hipEventDestroy(begin);
      (void)ignored;
    }
    if (end) {
      const hipError_t ignored = hipEventDestroy(end);
      (void)ignored;
    }
    light_native_model_free(model);
    return LIGHT_ERR_IO;
  }
  float upload = 0.0f;
  if (hipEventElapsedTime(&upload, begin, end) != hipSuccess) {
    const hipError_t ignored_begin = hipEventDestroy(begin);
    const hipError_t ignored_end = hipEventDestroy(end);
    (void)ignored_begin;
    (void)ignored_end;
    light_native_model_free(model);
    return LIGHT_ERR_IO;
  }
  const hipError_t ignored_begin = hipEventDestroy(begin);
  const hipError_t ignored_end = hipEventDestroy(end);
  (void)ignored_begin;
  (void)ignored_end;
  model->upload_ms = ms(upload_begin, clock_type::now());
  model->upload_gpu_ms = upload;
  // The synchronized upload above is the last reader of the host weights.
  // Keep only the owned metadata/tokenizer and GPU copy. Retaining the mapped
  // 17 GiB source can exhaust system RAM during a later startup KV resize.
#if defined(_WIN32)
  if (!UnmapViewOfFile(model->host_mapping_base)) {
    light_native_model_free(model);
    return LIGHT_ERR_IO;
  }
  model->host_mapping_base = nullptr;
  CloseHandle((HANDLE)model->host_mapping_handle);
  CloseHandle((HANDLE)model->host_file_handle);
  model->host_mapping_handle = model->host_file_handle = nullptr;
#else
  std::free(model->host_weights);
#endif
  model->host_weights = nullptr;
  if (hipMemset(model->runtime.plan.region[LIGHT_RUNTIME_REGION_Q8_KV].address, 0,
                (size_t)model->runtime.plan.region[LIGHT_RUNTIME_REGION_Q8_KV].bytes) != hipSuccess ||
      hipMemset(model->runtime.plan.region[LIGHT_RUNTIME_REGION_RECURRENT].address, 0,
                (size_t)model->runtime.plan.region[LIGHT_RUNTIME_REGION_RECURRENT].bytes) != hipSuccess ||
      hipDeviceSynchronize() != hipSuccess) {
    light_native_model_free(model);
    return LIGHT_ERR_IO;
  }
  model->loaded = 1;
  return LIGHT_OK;
}

namespace {
light_status invalidate_kv(light_native_model *model) {
  model->loaded = 0u;
  model->kv_resize_failed = 1u;
  model->runtime.bound = 0u;
  model->runtime.external_kv_base = nullptr;
  model->runtime.external_kv_bytes = 0u;
  model->runtime.plan.region[LIGHT_RUNTIME_REGION_Q8_KV].address = nullptr;
  return LIGHT_ERR_STATE;
}
#if defined(LIGHT_NATIVE_KV_TEST_HOOKS)
uint32_t resize_fail_alloc = 0, resize_fail_restore = 0;
#endif
hipError_t resize_allocate(void **pointer, size_t bytes) {
#if defined(LIGHT_NATIVE_KV_TEST_HOOKS)
  if (resize_fail_alloc) { --resize_fail_alloc; return hipErrorOutOfMemory; }
#endif
  return hipMalloc(pointer, bytes);
}
hipError_t resize_restore(void *pointer, const void *host, size_t bytes) {
#if defined(LIGHT_NATIVE_KV_TEST_HOOKS)
  if (resize_fail_restore) { --resize_fail_restore; return hipErrorUnknown; }
#endif
  return bytes ? hipMemcpy(pointer, host, bytes, hipMemcpyHostToDevice) : hipSuccess;
}
}
#if defined(LIGHT_NATIVE_KV_TEST_HOOKS)
extern "C" void light_native_kv_test_failures(uint32_t allocations, uint32_t restores) {
  resize_fail_alloc = allocations; resize_fail_restore = restores;
}
#endif
extern "C" light_status light_native_model_freeze_kv(light_native_model *model) {
  if (!model || !model->loaded || model->kv_resize_failed ||
      !light_runtime_kv_capacity_tokens(&model->runtime) ||
      model->device_kv != model->runtime.external_kv_base ||
      model->device_kv_bytes != model->runtime.external_kv_bytes)
    return LIGHT_ERR_STATE;
  if (model->runtime.q8_lock || model->runtime.q8_owner_token) return LIGHT_ERR_BUSY;
  model->kv_capacity_frozen = 1u;
  return LIGHT_OK;
}
extern "C" light_status light_native_model_resize_kv(light_native_model *model,
    uint32_t capacity_tokens, uint32_t preserve_tokens) {
  if (!model || model->kv_capacity_frozen || !model->loaded || model->kv_resize_failed || !model->device_kv ||
      model->runtime.plan.reserved != LIGHT_RUNTIME_PLAN_EXTERNAL_KV)
    return LIGHT_ERR_STATE;
  const uint32_t old_tokens = light_runtime_kv_capacity_tokens(&model->runtime);
  if (!old_tokens || model->device_kv != model->runtime.external_kv_base ||
      model->device_kv_bytes != model->runtime.external_kv_bytes)
    return invalidate_kv(model);
  if (capacity_tokens < LIGHT_RUNTIME_PREFILL_ROWS ||
      capacity_tokens > LIGHT_RUNTIME_KV_ARENA_TOKENS || capacity_tokens % 256u ||
      preserve_tokens > old_tokens || preserve_tokens > capacity_tokens)
    return LIGHT_ERR_ARGUMENT;
  if (model->runtime.q8_lock || model->runtime.q8_owner_token) return LIGHT_ERR_BUSY;
  if (hipDeviceSynchronize() != hipSuccess) return invalidate_kv(model);
  if (capacity_tokens == old_tokens) return LIGHT_OK;
  light_runtime_sizes sizes = model->runtime.plan.sizes;
  sizes.q8_kv_bytes = (uint64_t)capacity_tokens * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN;
  light_runtime_plan target{};
  light_status status = light_runtime_plan_compile_external_kv(&target, &model->plan,
      model->inventory.tensor_count, &sizes);
  if (status != LIGHT_OK) return status;
  if (sizes.q8_kv_bytes > SIZE_MAX ||
      (uint64_t)preserve_tokens * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN > SIZE_MAX)
    return LIGHT_ERR_NOMEM;
  const size_t preserve_bytes = (size_t)((uint64_t)preserve_tokens * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN);
  void *host = preserve_bytes ? std::malloc(preserve_bytes) : nullptr;
  if (preserve_bytes && !host) return LIGHT_ERR_NOMEM;
  if (preserve_bytes && hipMemcpy(host, model->device_kv, preserve_bytes, hipMemcpyDeviceToHost) != hipSuccess) {
    std::free(host);
    return LIGHT_ERR_IO; // Old allocation has not been changed.
  }
  const light_runtime_plan old_plan = model->runtime.plan;
  const uint64_t old_bytes = model->device_kv_bytes;
  if (hipFree(model->device_kv) != hipSuccess) {
    // A failed device free has uncertain ownership. Never publish or retry an
    // uncertain pointer; the fatal process teardown must reclaim driver state.
    model->device_kv = nullptr;
    model->device_kv_bytes = 0u;
    std::free(host);
    return invalidate_kv(model);
  }
  model->device_kv = nullptr;
  model->device_kv_bytes = 0;
  model->runtime.bound = 0u;
  model->runtime.external_kv_base = nullptr;
  model->runtime.external_kv_bytes = 0u;
  model->runtime.plan.region[LIGHT_RUNTIME_REGION_Q8_KV].address = nullptr;
  // Attempt target first, then restore the old capacity on a recoverable error.
  light_status original_error = LIGHT_ERR_NOMEM;
  for (uint32_t attempt = 0; attempt < 2; ++attempt) {
    const light_runtime_plan &plan = attempt ? old_plan : target;
    const uint64_t bytes = attempt ? old_bytes : sizes.q8_kv_bytes;
    void *allocation = nullptr;
    if (resize_allocate(&allocation, (size_t)bytes) != hipSuccess) continue;
    status = LIGHT_ERR_IO;
    if (hipMemset(allocation, 0, (size_t)bytes) == hipSuccess &&
        resize_restore(allocation, host, preserve_bytes) == hipSuccess &&
        hipDeviceSynchronize() == hipSuccess) {
      status = light_runtime_bind_external_kv(&model->runtime, &plan,
          model->device_arena, model->device_arena_bytes, allocation, bytes);
    }
    if (status == LIGHT_OK) {
      model->device_kv = allocation; model->device_kv_bytes = bytes;
      std::free(host);
      return attempt ? original_error : LIGHT_OK;
    }
    original_error = status;
    if (hipFree(allocation) != hipSuccess) {
      break;
    }
  }
  std::free(host);
  return invalidate_kv(model);
}

extern "C" const void *light_native_tensor_device(
    const light_native_model *model, uint32_t tensor_index) {
  if (!model || !model->loaded || tensor_index >= model->inventory.tensor_count)
    return nullptr;
  const light_gguf_tensor *tensor = &model->inventory.tensors[tensor_index];
  if (tensor->byte_offset < model->inventory.data_offset) return nullptr;
  uint64_t offset = tensor->byte_offset - model->inventory.data_offset;
  if (offset > model->weight_bytes || tensor->byte_size > model->weight_bytes - offset)
    return nullptr;
  return static_cast<const unsigned char *>(model->device_weights) + offset;
}
