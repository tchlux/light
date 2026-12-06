#include "light.h"
#include "light_executor.h"
#include "light_native.h"
#include "light_q5k_qkv_prefill.h"
#include "light_q8_1_ds4.h"
#include "light_quant.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include <vector>
#ifdef _WIN32
// clang-format off
#include <windows.h>
#include <psapi.h>
// clang-format on
#endif

static uint64_t peak_host_bytes() {
#ifdef _WIN32
  PROCESS_MEMORY_COUNTERS_EX counters{};
  counters.cb = sizeof(counters);
  if (GetProcessMemoryInfo(GetCurrentProcess(),
                           (PROCESS_MEMORY_COUNTERS *)&counters,
                           sizeof(counters)))
    return (uint64_t)counters.PeakWorkingSetSize;
#endif
  return 0;
}

static bool environment_flag(const char *name) {
#ifdef _WIN32
  char *value = nullptr;
  size_t length = 0;
  const int result = _dupenv_s(&value, &length, name);
  const bool present = result == 0 && value != nullptr;
  std::free(value);
  return present;
#else
  return std::getenv(name) != nullptr;
#endif
}

int main(int argc, char **argv) {
  const char *path = nullptr;
  const char *prompt = "The capital of France is";
  bool delta_smoke = false, attention_smoke = false, full_forward = false;
  bool embedding_smoke = false, delta_core = false, delta_projections = false;
  bool delta_ffn = false;
  bool wmma_smoke = false;
  bool profile_native = false;
  bool dynamic_reservations = false;
  uint32_t generate = 1u;
  uint32_t batch_test = 0u;
  uint32_t batch_generate = 1u;
  uint32_t synthetic_tokens = 0u;
  bool tokenize_special = false;
  for (int i = 1; i < argc; ++i)
    if (!std::strcmp(argv[i], "-m") && i + 1 < argc)
      path = argv[++i];
    else if (!std::strcmp(argv[i], "-p") && i + 1 < argc)
      prompt = argv[++i];
    else if (!std::strcmp(argv[i], "--delta-smoke"))
      delta_smoke = true;
    else if (!std::strcmp(argv[i], "--attention-smoke"))
      attention_smoke = true;
    else if (!std::strcmp(argv[i], "--full-forward"))
      full_forward = true;
    else if (!std::strcmp(argv[i], "--embedding-smoke"))
      embedding_smoke = true;
    else if (!std::strcmp(argv[i], "--delta-core"))
      delta_core = true;
    else if (!std::strcmp(argv[i], "--delta-projections"))
      delta_projections = true;
    else if (!std::strcmp(argv[i], "--delta-ffn"))
      delta_ffn = true;
    else if (!std::strcmp(argv[i], "--wmma-smoke"))
      wmma_smoke = true;
    else if (!std::strcmp(argv[i], "--profile"))
      profile_native = true;
    else if (!std::strcmp(argv[i], "--dynamic-reservations"))
      dynamic_reservations = true;
    else if (!std::strcmp(argv[i], "--generate") && i + 1 < argc) {
      generate = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
      full_forward = true;
    } else if (!std::strcmp(argv[i], "--batch") && i + 1 < argc)
      batch_test = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--batch-generate") && i + 1 < argc)
      batch_generate = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--tokens") && i + 1 < argc)
      synthetic_tokens = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--special"))
      tokenize_special = true;
  if (!path) {
    std::fprintf(stderr, "usage: %s -m MODEL\n", argv[0]);
    return 2;
  }
  light_native_model model;
  light_native_model_init(&model);
  light_status status = light_native_model_load(&model, path);
  if (status != LIGHT_OK) {
    std::fprintf(stderr, "light_native_load=fail status=%s\n",
                 light_status_string(status));
    light_native_model_free(&model);
    return 3;
  }
  std::fprintf(stderr,
               "light_native_load=pass tensors=%llu blocks=%u weights=%llu "
               "arena=%llu kv=%llu recurrent=%llu read_ms=%.3f upload_ms=%.3f "
               "upload_gpu_ms=%.3f\n",
               (unsigned long long)model.inventory.tensor_count,
               model.plan.transformer_blocks,
               (unsigned long long)model.weight_bytes,
               (unsigned long long)model.device_arena_bytes,
               (unsigned long long)model.runtime.plan.sizes.q8_kv_bytes,
               (unsigned long long)model.runtime.plan.sizes.recurrent_bytes,
               model.read_ms, model.upload_ms, model.upload_gpu_ms);
  uint64_t workspace_bytes = 0;
  for (uint32_t region = LIGHT_RUNTIME_REGION_RESIDUAL_PING;
       region < LIGHT_RUNTIME_REGION_Q8_KV; ++region)
    workspace_bytes += model.runtime.plan.region[region].bytes;
  workspace_bytes +=
      model.runtime.plan.region[LIGHT_RUNTIME_REGION_LOGITS].bytes;
  workspace_bytes +=
      model.runtime.plan.region[LIGHT_RUNTIME_REGION_PROFILE].bytes;
  std::fprintf(stderr,
               "light_memory host_bytes=%llu vram_bytes=%llu "
               "persistent_state_bytes=%llu workspace_bytes=%llu "
               "peak_host_bytes=%llu\n",
               (unsigned long long)model.weight_bytes,
               (unsigned long long)model.device_arena_bytes,
               (unsigned long long)(model.runtime.plan.sizes.q8_kv_bytes +
                                    model.runtime.plan.sizes.recurrent_bytes),
               (unsigned long long)workspace_bytes,
               (unsigned long long)peak_host_bytes());
  if (profile_native) {
    std::vector<unsigned char> used(model.inventory.tensor_count, 0u);
    for (uint32_t layer = 0; layer < model.plan.transformer_blocks; ++layer)
      for (uint32_t role = 0; role < LIGHT_GGUF_ROLE_COUNT; ++role) {
        const int32_t index = model.plan.block[layer].tensor_index[role];
        if (index >= 0)
          used[(uint32_t)index] = 1u;
      }
    for (uint32_t role = 0; role < LIGHT_GGUF_ROLE_COUNT; ++role) {
      const int32_t index = model.plan.global_index[role];
      if (index >= 0 && role != LIGHT_GGUF_ROLE_TOKEN_EMBEDDING)
        used[(uint32_t)index] = 1u;
    }
    uint64_t type_bytes[32] = {}, scheduled_bytes = 0u;
    for (uint64_t i = 0; i < model.inventory.tensor_count; ++i)
      if (used[i]) {
        const light_gguf_tensor &tensor = model.inventory.tensors[i];
        scheduled_bytes += tensor.byte_size;
        if (tensor.ggml_type < 32u)
          type_bytes[tensor.ggml_type] += tensor.byte_size;
      }
    const int32_t embedding_index =
        model.plan.global_index[LIGHT_GGUF_ROLE_TOKEN_EMBEDDING];
    uint64_t embedding_row_bytes = 0u;
    if (embedding_index >= 0) {
      const light_gguf_tensor &embedding =
          model.inventory.tensors[embedding_index];
      embedding_row_bytes =
          embedding.dims[1] ? embedding.byte_size / embedding.dims[1] : 0u;
    }
    scheduled_bytes += embedding_row_bytes;
    std::fprintf(stderr,
                 "light_decode_weight_map scheduled_bytes=%llu "
                 "embedding_row_bytes=%llu\n",
                 (unsigned long long)scheduled_bytes,
                 (unsigned long long)embedding_row_bytes);
    for (uint32_t type = 0; type < 32u; ++type)
      if (type_bytes[type])
        std::fprintf(
            stderr,
            "light_decode_weight_type type=%u bytes=%llu percent=%.3f\n", type,
            (unsigned long long)type_bytes[type],
            scheduled_bytes ? 100.0 * type_bytes[type] / scheduled_bytes : 0.0);
  }
  uint32_t count = 0;
  status = tokenize_special
               ? light_tokenize_special(&model.tokenizer, prompt, nullptr, 0,
                                        &count, 0)
               : light_tokenize(&model.tokenizer, prompt, nullptr, 0, &count,
                                0);
  if (status != LIGHT_ERR_NOMEM) {
    std::fprintf(stderr, "light_tokenize=fail status=%s\n",
                 light_status_string(status));
    light_native_model_free(&model);
    return 4;
  }
  std::vector<uint32_t> tokens(count);
  status = tokenize_special
               ? light_tokenize_special(&model.tokenizer, prompt,
                                        tokens.data(), count, &count, 0)
               : light_tokenize(&model.tokenizer, prompt, tokens.data(), count,
                                &count, 0);
  if (status != LIGHT_OK) {
    std::fprintf(stderr, "light_tokenize=fail status=%s\n",
                 light_status_string(status));
    light_native_model_free(&model);
    return 4;
  }
  if (synthetic_tokens) {
    std::vector<uint32_t> repeated(synthetic_tokens);
    for (uint32_t i = 0; i < synthetic_tokens; ++i)
      repeated[i] = tokens[i % count];
    tokens.swap(repeated);
    count = synthetic_tokens;
  }
  std::fprintf(stderr, "light_tokenize=pass tokens=%u ids=", count);
  for (uint32_t i = 0; i < count && (tokenize_special || i < 16u); ++i)
    std::fprintf(stderr, "%u,", tokens[i]);
  if (count > 16u)
    std::fprintf(stderr, "...");
  std::fprintf(stderr, "\n");
  if (wmma_smoke) {
    const light_gguf_tensor *tensor =
        light_gguf_find(&model.inventory, "blk.0.attn_qkv.weight");
    uint16_t *input = nullptr;
    float *output = nullptr;
    hipEvent_t begin = nullptr, end = nullptr;
    if (!tensor || tensor->ggml_type != 13u ||
        hipMalloc((void **)&input, 512ull * 5120ull * 2ull) != hipSuccess ||
        hipMalloc((void **)&output, 512ull * 10240ull * 4ull) != hipSuccess ||
        hipMemset(input, 0x3c, 512ull * 5120ull * 2ull) != hipSuccess ||
        hipEventCreate(&begin) != hipSuccess ||
        hipEventCreate(&end) != hipSuccess ||
        light_fixed_wmma_m512(
            output, input,
            light_native_tensor_device(
                &model, (uint32_t)(tensor - model.inventory.tensors)),
            tensor->ggml_type, 10240u, 5120u, nullptr) != LIGHT_OK ||
        hipDeviceSynchronize() != hipSuccess ||
        hipEventRecord(begin) != hipSuccess ||
        light_fixed_wmma_m512(
            output, input,
            light_native_tensor_device(
                &model, (uint32_t)(tensor - model.inventory.tensors)),
            tensor->ggml_type, 10240u, 5120u, nullptr) != LIGHT_OK ||
        hipEventRecord(end) != hipSuccess ||
        hipEventSynchronize(end) != hipSuccess) {
      std::fprintf(stderr, "light_wmma_smoke=fail hip=%s\n",
                   hipGetErrorString(hipGetLastError()));
      light_native_model_free(&model);
      return 14;
    }
    float ms = 0;
    (void)hipEventElapsedTime(&ms, begin, end);
    std::fprintf(
        stderr,
        "light_wmma_smoke=pass tensor=blk.0.attn_qkv.weight event_ms=%.3f\n",
        ms);
    std::vector<float> fixed_output(512ull * 10240ull);
    if (hipMemcpy(fixed_output.data(), output,
                  fixed_output.size() * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess) {
      std::fprintf(stderr, "light_wmma_copy=fail\n");
      light_native_model_free(&model);
      return 15;
    }
    if (hipEventRecord(begin) != hipSuccess ||
        light_q5k_qkv_m512_launch(
            output, input,
            (const uint8_t *)light_native_tensor_device(
                &model, (uint32_t)(tensor - model.inventory.tensors)),
            nullptr) != LIGHT_OK ||
        hipEventRecord(end) != hipSuccess ||
        hipEventSynchronize(end) != hipSuccess) {
      std::fprintf(stderr, "light_q5k_specialized_smoke=fail hip=%s\n",
                   hipGetErrorString(hipGetLastError()));
      light_native_model_free(&model);
      return 15;
    }
    ms = 0;
    (void)hipEventElapsedTime(&ms, begin, end);
    std::fprintf(stderr, "light_q5k_specialized_smoke=pass event_ms=%.3f\n",
                 ms);
    std::vector<float> reference_output(fixed_output.size());
    if (hipMemcpy(reference_output.data(), output,
                  reference_output.size() * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess) {
      std::fprintf(stderr, "light_q5k_copy=fail\n");
      light_native_model_free(&model);
      return 16;
    }
    double max_abs = 0.0;
    for (size_t i = 0; i < fixed_output.size(); ++i)
      max_abs = std::fmax(max_abs, std::fabs((double)fixed_output[i] -
                                             (double)reference_output[i]));
    std::fprintf(stderr, "light_wmma_compare=max_abs=%.8g tolerance=0.02 %s\n",
                 max_abs, max_abs <= 0.02 ? "pass" : "fail");
    if (max_abs > 0.02) {
      light_native_model_free(&model);
      return 17;
    }
    {
      const light_gguf_tensor *q4 =
          light_gguf_find(&model.inventory, "blk.3.ffn_gate.weight");
      float *qx = nullptr, *qgot = nullptr, *qref = nullptr;
      unsigned char *qpacked = nullptr;
      std::vector<float> hqx(512ull * 5120ull), hgot(512ull * 17408ull),
          href(512ull * 17408ull);
      for (size_t i = 0; i < hqx.size(); ++i)
        hqx[i] = (float)((int)(i % 251u) - 125) / 125.0f;
      if (!q4 || q4->ggml_type != 12u || q4->dims[0] != 5120u ||
          q4->dims[1] != 17408u ||
          hipMalloc((void **)&qx, hqx.size() * sizeof(float)) != hipSuccess ||
          hipMalloc((void **)&qpacked, 512ull * 40ull * 144ull) != hipSuccess ||
          hipMalloc((void **)&qgot, hgot.size() * sizeof(float)) !=
              hipSuccess ||
          hipMalloc((void **)&qref, href.size() * sizeof(float)) !=
              hipSuccess ||
          hipMemcpy(qx, hqx.data(), hqx.size() * sizeof(float),
                    hipMemcpyHostToDevice) != hipSuccess ||
          light_q8_1_ds4_pack(qpacked, qx, 512u, 5120u, nullptr) != LIGHT_OK ||
          light_q4k_q8_m512_launch(
              qgot, qpacked,
              light_native_tensor_device(
                  &model, (uint32_t)(q4 - model.inventory.tensors)),
              17408u, 5120u, nullptr) != LIGHT_OK ||
          light_quant_matmul_f32(
              qref, qx,
              light_native_tensor_device(
                  &model, (uint32_t)(q4 - model.inventory.tensors)),
              12u, 512u, 17408u, 5120u, nullptr) != LIGHT_OK ||
          hipMemcpy(hgot.data(), qgot, hgot.size() * sizeof(float),
                    hipMemcpyDeviceToHost) != hipSuccess ||
          hipMemcpy(href.data(), qref, href.size() * sizeof(float),
                    hipMemcpyDeviceToHost) != hipSuccess) {
        std::fprintf(stderr, "light_q4k_iwmma_compare=setup_fail\n");
        light_native_model_free(&model);
        return 18;
      }
      double q4_max = 0.0;
      size_t worst = 0;
      for (size_t i = 0; i < hgot.size(); ++i) {
        if (!std::isfinite(hgot[i]) || !std::isfinite(href[i])) {
          std::fprintf(
              stderr,
              "light_q4k_iwmma_compare=nonfinite index=%zu got=%g ref=%g\n", i,
              hgot[i], href[i]);
          light_native_model_free(&model);
          return 19;
        }
        const double error = std::fabs((double)hgot[i] - href[i]);
        if (error > q4_max) {
          q4_max = error;
          worst = i;
        }
      }
      std::fprintf(stderr,
                   "light_q4k_iwmma_compare=max_abs=%.8g worst_row=%zu "
                   "worst_col=%zu got=%g ref=%g sample0=%g sample1=%g\n",
                   q4_max, worst / 17408u, worst % 17408u, hgot[worst],
                   href[worst], hgot[0], hgot[1]);
      (void)hipFree(qref);
      (void)hipFree(qgot);
      (void)hipFree(qpacked);
      (void)hipFree(qx);
    }
    (void)hipEventDestroy(end);
    (void)hipEventDestroy(begin);
    (void)hipFree(output);
    (void)hipFree(input);
  }
  if (embedding_smoke) {
    int32_t index = model.plan.global_index[LIGHT_GGUF_ROLE_TOKEN_EMBEDDING];
    std::vector<float> output((uint64_t)count * 5120u);
    uint32_t *device_tokens = nullptr;
    float *device_output = nullptr;
    if (index < 0 ||
        hipMalloc((void **)&device_tokens, count * sizeof(uint32_t)) !=
            hipSuccess ||
        hipMalloc((void **)&device_output, output.size() * sizeof(float)) !=
            hipSuccess ||
        hipMemcpy(device_tokens, tokens.data(), count * sizeof(uint32_t),
                  hipMemcpyHostToDevice) != hipSuccess ||
        light_quant_gather_f32(
            device_output, device_tokens,
            light_native_tensor_device(&model, (uint32_t)index),
            model.inventory.tensors[index].ggml_type, count, 5120u, 248320u,
            nullptr) != LIGHT_OK ||
        hipMemcpy(output.data(), device_output, output.size() * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess) {
      std::fprintf(stderr, "light_embedding=fail\n");
      if (device_output)
        (void)hipFree(device_output);
      if (device_tokens)
        (void)hipFree(device_tokens);
      light_native_model_free(&model);
      return 8;
    }
    double checksum = 0.0;
    for (float value : output)
      checksum += value;
    std::fprintf(stderr,
                 "light_embedding=pass rows=%u checksum=%.9g sample0=%.9g "
                 "sample_last=%.9g\n",
                 count, checksum, output.front(), output.back());
    (void)hipFree(device_output);
    (void)hipFree(device_tokens);
  }
  if (delta_projections) {
    constexpr uint32_t widths[] = {5120u, 10240u, 6144u, 48u, 48u};
    const char *names[] = {"norm", "qkv", "gate", "alpha", "beta"};
    std::vector<float> output((uint64_t)count * 21600u);
    light_executor executor;
    light_executor_init(&executor);
    status = light_executor_bind(&executor, &model, 1u);
    if (status == LIGHT_OK)
      status = light_executor_delta_projection_smoke(
          &executor, 0u, tokens.data(), count, output.data(), output.size());
    if (status != LIGHT_OK) {
      std::fprintf(stderr, "light_delta_projections=fail status=%s\n",
                   light_status_string(status));
      light_native_model_free(&model);
      return 9;
    }
    uint64_t offset = 0;
    for (uint32_t stage = 0; stage < 5u; ++stage) {
      uint64_t n = (uint64_t)count * widths[stage];
      double checksum = 0.0;
      for (uint64_t i = 0; i < n; ++i)
        checksum += output[offset + i];
      std::fprintf(stderr,
                   "light_delta_projection=%s checksum=%.9g sample0=%.9g "
                   "sample_last=%.9g\n",
                   names[stage], checksum, output[offset],
                   output[offset + n - 1u]);
      offset += n;
    }
  }
  if (delta_ffn) {
    constexpr uint32_t widths[] = {5120u, 17408u, 17408u, 17408u, 5120u, 5120u};
    const char *names[] = {"ffn_norm", "gate", "up", "act", "down", "block"};
    std::vector<float> output((uint64_t)count * 67584u);
    light_executor executor;
    light_executor_init(&executor);
    status = light_executor_bind(&executor, &model, 1u);
    if (status == LIGHT_OK)
      status = light_executor_delta_ffn_smoke(
          &executor, 0u, tokens.data(), count, output.data(), output.size());
    if (status != LIGHT_OK) {
      std::fprintf(stderr, "light_delta_ffn=fail status=%s\n",
                   light_status_string(status));
      light_native_model_free(&model);
      return 10;
    }
    uint64_t offset = 0;
    for (uint32_t stage = 0; stage < 6u; stage++) {
      uint64_t n = (uint64_t)count * widths[stage];
      double checksum = 0;
      for (uint64_t i = 0; i < n; i++)
        checksum += output[offset + i];
      std::fprintf(
          stderr,
          "light_delta_ffn=%s checksum=%.9g sample0=%.9g sample_last=%.9g\n",
          names[stage], checksum, output[offset], output[offset + n - 1u]);
      offset += n;
    }
  }
  if (delta_smoke || delta_core) {
    light_executor executor;
    light_executor_init(&executor);
    status = light_executor_bind(&executor, &model, 1u);
    std::vector<float> output((uint64_t)count * 5120u);
    if (status == LIGHT_OK)
      status =
          delta_core
              ? light_executor_delta_core_smoke(&executor, 0u, tokens.data(),
                                                count, output.data(),
                                                output.size())
              : light_executor_delta_block_smoke(&executor, 0u, tokens.data(),
                                                 count, output.data(),
                                                 output.size());
    if (status != LIGHT_OK) {
      std::fprintf(stderr, "light_delta_block=fail status=%s\n",
                   light_status_string(status));
      light_native_model_free(&model);
      return 5;
    }
    double checksum = 0.0;
    for (float value : output)
      checksum += value;
    std::fprintf(stderr,
                 "light_delta_%s=pass layer=0 rows=%u checksum=%.9g "
                 "sample0=%.9g sample_last=%.9g\n",
                 delta_core ? "core" : "block", count, checksum, output.front(),
                 output.back());
  }
  if (attention_smoke || full_forward) {
    light_executor executor;
    light_executor_init(&executor);
    status = light_executor_bind(&executor, &model, 1u);
    if (status == LIGHT_OK)
      status = light_executor_reset(&executor);
    if (attention_smoke) {
      std::vector<float> output((uint64_t)count * 5120u);
      if (status == LIGHT_OK)
        status = light_executor_attention_block_smoke(
            &executor, 3u, tokens.data(), count, output.data(), output.size());
      if (status != LIGHT_OK) {
        std::fprintf(stderr, "light_attention_block=fail status=%s\n",
                     light_status_string(status));
        light_native_model_free(&model);
        return 6;
      }
      double checksum = 0.0;
      for (float value : output)
        checksum += value;
      std::fprintf(stderr,
                   "light_attention_block=pass layer=3 rows=%u checksum=%.9g "
                   "sample0=%.9g sample_last=%.9g\n",
                   count, checksum, output.front(), output.back());
    }
    if (full_forward) {
      std::vector<float> logits(248320u);
      if (environment_flag("LIGHT_WARM_PREFILL")) {
        status = light_executor_forward(&executor, tokens.data(), count,
                                        logits.data(), (uint32_t)logits.size());
        if (status == LIGHT_OK)
          status = light_executor_reset(&executor);
      }
      light_executor_profile_result prefill_profile{}, decode_profile{};
      light_executor_profile_enable(&executor, profile_native ? 1 : 0);
      light_executor_profile_reset(&executor);
      using clock = std::chrono::steady_clock;
      const auto prefill_begin = clock::now();
      if (status == LIGHT_OK)
        status = light_executor_forward(&executor, tokens.data(), count,
                                        logits.data(), (uint32_t)logits.size());
      const auto prefill_end = clock::now();
      if (profile_native) {
        (void)light_executor_profile_get(&executor, &prefill_profile);
        light_executor_profile_reset(&executor);
      }
      if (status != LIGHT_OK) {
        std::fprintf(stderr, "light_forward=fail status=%s\n",
                     light_status_string(status));
        light_native_model_free(&model);
        return 7;
      }
      uint32_t best = 0;
      const auto sample_begin = clock::now();
      for (uint32_t i = 1; i < logits.size(); ++i)
        if (logits[i] > logits[best])
          best = i;
      const double first_sample_ms =
          std::chrono::duration<double, std::milli>(clock::now() - sample_begin)
              .count();
      double sample_ms = first_sample_ms;
      double decode_ms = 0.0;
      std::vector<uint32_t> generated_ids;
      generated_ids.push_back(best);
      std::fprintf(stderr, "light_forward=pass prompt_tokens=%u greedy_ids=%u",
                   count, best);
      for (uint32_t step = 1u; step < generate; ++step) {
        uint32_t input = best;
        const auto decode_begin = clock::now();
        status = light_executor_forward(&executor, &input, 1u, logits.data(),
                                        (uint32_t)logits.size());
        decode_ms += std::chrono::duration<double, std::milli>(clock::now() -
                                                               decode_begin)
                         .count();
        if (status != LIGHT_OK)
          break;
        best = 0;
        const auto decode_sample_begin = clock::now();
        for (uint32_t i = 1; i < logits.size(); ++i)
          if (logits[i] > logits[best])
            best = i;
        sample_ms += std::chrono::duration<double, std::milli>(
                         clock::now() - decode_sample_begin)
                         .count();
        generated_ids.push_back(best);
        std::fprintf(stderr, ",%u", best);
      }
      if (status != LIGHT_OK) {
        std::fprintf(stderr, " decode_status=%s\n",
                     light_status_string(status));
        light_native_model_free(&model);
        return 11;
      }
      const double prefill_ms =
          std::chrono::duration<double, std::milli>(prefill_end - prefill_begin)
              .count();
      std::string generated_text;
      for (uint32_t id : generated_ids) {
        uint32_t bytes = 0;
        if (light_token_piece(&model.tokenizer, id, nullptr, 0, &bytes) !=
            LIGHT_ERR_NOMEM)
          continue;
        const size_t old = generated_text.size();
        generated_text.resize(old + bytes);
        if (light_token_piece(&model.tokenizer, id, generated_text.data() + old,
                              bytes, &bytes) != LIGHT_OK)
          generated_text.resize(old);
      }
      std::fprintf(stderr,
                   " final_logit=%.9g prefill_ms=%.3f prefill_tps=%.3f "
                   "ttft_ms=%.3f "
                   "decode_ms=%.3f decode_tps=%.3f sampling_ms=%.3f text=%s\n",
                   logits[best], prefill_ms, 1000.0 * count / prefill_ms,
                   prefill_ms + first_sample_ms, decode_ms,
                   generate > 1u ? 1000.0 * (generate - 1u) / decode_ms : 0.0,
                   sample_ms, generated_text.c_str());
      if (profile_native) {
        (void)light_executor_profile_get(&executor, &decode_profile);
        static const char *names[LIGHT_EXEC_PROFILE_GROUP_COUNT] = {
            "embedding",
            "rmsnorm",
            "position",
            "delta_projection",
            "delta_conv",
            "delta_controls",
            "delta_scan",
            "delta_norm_gate",
            "attention_qkv",
            "kv_store",
            "attention",
            "attention_output",
            "ffn_gate",
            "ffn_up",
            "ffn_activation",
            "ffn_down",
            "output_projection",
            "residual",
            "other"};
        for (uint32_t phase = 0; phase < 2u; ++phase) {
          const light_executor_profile_result &p =
              phase ? decode_profile : prefill_profile;
          double total = 0.0;
          uint64_t launches = 0;
          for (uint32_t g = 0; g < LIGHT_EXEC_PROFILE_GROUP_COUNT; ++g) {
            total += p.gpu_ms[g];
            launches += p.kernel_launches[g];
          }
          std::fprintf(stderr,
                       "light_profile phase=%s gpu_ms=%.3f dispatch_ms=%.3f "
                       "sync_ms=%.3f launches=%llu\n",
                       phase ? "decode" : "prefill", total, p.cpu_dispatch_ms,
                       p.synchronization_ms, (unsigned long long)launches);
          for (uint32_t g = 0; g < LIGHT_EXEC_PROFILE_GROUP_COUNT; ++g)
            if (p.kernel_launches[g])
              std::fprintf(stderr,
                           "light_profile_group phase=%s group=%s gpu_ms=%.3f "
                           "percent=%.2f launches=%llu\n",
                           phase ? "decode" : "prefill", names[g], p.gpu_ms[g],
                           total ? 100.0 * p.gpu_ms[g] / total : 0.0,
                           (unsigned long long)p.kernel_launches[g]);
        }
      }
    }
  }
  if (batch_test) {
    if (batch_test != 1u && batch_test != 2u && batch_test != 4u &&
        batch_test != 8u) {
      std::fprintf(stderr, "light_batch=fail invalid_batch=%u\n", batch_test);
      light_native_model_free(&model);
      return 12;
    }
    light_executor executor;
    light_executor_init(&executor);
    status = light_executor_bind(&executor, &model, batch_test);
    if (status == LIGHT_OK)
      status = light_executor_reset(&executor);
    if (status == LIGHT_OK && dynamic_reservations) {
      std::vector<light_executor_sequence> sequences(batch_test);
      uint32_t base = 0u;
      const uint32_t reservation =
          ((count + batch_generate + 256u) / 256u) * 256u;
      for (uint32_t row = 0; row < batch_test; row++) {
        sequences[row] = {(uint64_t)row + 1u, base, reservation, 0u, row, 1u};
        base += reservation;
      }
      if (base > LIGHT_RUNTIME_KV_ARENA_TOKENS)
        status = LIGHT_ERR_NOMEM;
      else
        status = light_executor_bind_sequences(&executor, sequences.data(),
                                               batch_test);
    }
    light_executor_profile_result batch_decode_profile{};
    std::vector<uint32_t> inputs((uint64_t)batch_test * count);
    for (uint32_t row = 0; row < batch_test; row++)
      std::memcpy(inputs.data() + (uint64_t)row * count, tokens.data(),
                  count * sizeof(uint32_t));
    std::vector<float> logits((uint64_t)batch_test * 248320u);
    const auto batch_prefill_begin = std::chrono::steady_clock::now();
    if (status == LIGHT_OK)
      status = light_executor_forward_batch(&executor, inputs.data(), count,
                                            logits.data(), logits.size());
    const double batch_prefill_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - batch_prefill_begin)
            .count();
    if (status != LIGHT_OK) {
      std::fprintf(stderr, "light_batch=fail status=%s\n",
                   light_status_string(status));
      light_native_model_free(&model);
      return 13;
    }
    std::fprintf(stderr,
                 "light_batch=pass batch=%u prompt_greedy_ids=", batch_test);
    std::vector<uint32_t> next(batch_test);
    std::vector<uint32_t> batch_history((uint64_t)batch_test * batch_generate);
    for (uint32_t row = 0; row < batch_test; row++) {
      float *p = logits.data() + (uint64_t)row * 248320u;
      uint32_t best = 0;
      for (uint32_t i = 1; i < 248320u; i++)
        if (p[i] > p[best])
          best = i;
      next[row] = best;
      std::fprintf(stderr, "%s%u", row ? "," : "", best);
    }
    light_executor_profile_enable(&executor, profile_native ? 1 : 0);
    light_executor_profile_reset(&executor);
    const auto batch_decode_begin = std::chrono::steady_clock::now();
    for (uint32_t step = 0; step < batch_generate; step++) {
      status = light_executor_forward_batch(&executor, next.data(), 1u,
                                            logits.data(), logits.size());
      if (status != LIGHT_OK)
        break;
      for (uint32_t row = 0; row < batch_test; row++) {
        float *p = logits.data() + (uint64_t)row * 248320u;
        uint32_t best = 0;
        for (uint32_t i = 1; i < 248320u; i++)
          if (p[i] > p[best])
            best = i;
        next[row] = best;
        batch_history[(uint64_t)row * batch_generate + step] = best;
      }
    }
    const double batch_decode_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - batch_decode_begin)
            .count();
    if (profile_native)
      (void)light_executor_profile_get(&executor, &batch_decode_profile);
    if (status != LIGHT_OK) {
      std::fprintf(stderr, " decode_status=%s\n", light_status_string(status));
      light_native_model_free(&model);
      return 18;
    }
    std::fprintf(stderr, " decode_greedy_ids=");
    for (uint32_t row = 0; row < batch_test; row++)
      std::fprintf(stderr, "%s%u", row ? "," : "", next[row]);
    std::fprintf(stderr,
                 " prefill_ms=%.3f aggregate_prefill_tps=%.3f decode_ms=%.3f "
                 "decode_step_ms=%.3f "
                 "aggregate_decode_tps=%.3f per_sequence_decode_tps=%.3f\n",
                 batch_prefill_ms,
                 1000.0 * batch_test * count / batch_prefill_ms,
                 batch_decode_ms, batch_decode_ms / batch_generate,
                 1000.0 * batch_test * batch_generate / batch_decode_ms,
                 1000.0 * batch_generate / batch_decode_ms);
    for (uint32_t row = 0; row < batch_test; row++) {
      std::fprintf(stderr, "light_batch_generated row=%u ids=", row);
      for (uint32_t step = 0; step < batch_generate; step++)
        std::fprintf(stderr, "%s%u", step ? "," : "",
                     batch_history[(uint64_t)row * batch_generate + step]);
      std::fprintf(stderr, "\n");
    }
    if (profile_native) {
      static const char *names[LIGHT_EXEC_PROFILE_GROUP_COUNT] = {
          "embedding",
          "rmsnorm",
          "position",
          "delta_projection",
          "delta_conv",
          "delta_controls",
          "delta_scan",
          "delta_norm_gate",
          "attention_qkv",
          "kv_store",
          "attention",
          "attention_output",
          "ffn_gate",
          "ffn_up",
          "ffn_activation",
          "ffn_down",
          "output_projection",
          "residual",
          "other"};
      double total = 0.0;
      uint64_t launches = 0;
      for (uint32_t g = 0; g < LIGHT_EXEC_PROFILE_GROUP_COUNT; g++) {
        total += batch_decode_profile.gpu_ms[g];
        launches += batch_decode_profile.kernel_launches[g];
      }
      std::fprintf(stderr,
                   "light_profile phase=batch_decode batch=%u gpu_ms=%.3f "
                   "dispatch_ms=%.3f sync_ms=%.3f launches=%llu\n",
                   batch_test, total, batch_decode_profile.cpu_dispatch_ms,
                   batch_decode_profile.synchronization_ms,
                   (unsigned long long)launches);
      for (uint32_t g = 0; g < LIGHT_EXEC_PROFILE_GROUP_COUNT; g++)
        if (batch_decode_profile.kernel_launches[g])
          std::fprintf(
              stderr,
              "light_profile_group phase=batch_decode batch=%u group=%s "
              "gpu_ms=%.3f percent=%.2f launches=%llu\n",
              batch_test, names[g], batch_decode_profile.gpu_ms[g],
              total ? 100.0 * batch_decode_profile.gpu_ms[g] / total : 0.0,
              (unsigned long long)batch_decode_profile.kernel_launches[g]);
    }
  }
  light_native_model_free(&model);
  return 0;
}
