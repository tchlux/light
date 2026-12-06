#include "light_model_plan.h"

#include <assert.h>
#include <cstdio>
#include <cstring>

static const light_gguf_role kFull[] = {
    LIGHT_GGUF_ROLE_ATTN_NORM, LIGHT_GGUF_ROLE_ATTN_POST_NORM,
    LIGHT_GGUF_ROLE_ATTN_Q, LIGHT_GGUF_ROLE_ATTN_K, LIGHT_GGUF_ROLE_ATTN_V,
    LIGHT_GGUF_ROLE_ATTN_O, LIGHT_GGUF_ROLE_ATTN_Q_NORM,
    LIGHT_GGUF_ROLE_ATTN_K_NORM, LIGHT_GGUF_ROLE_FFN_GATE,
    LIGHT_GGUF_ROLE_FFN_UP, LIGHT_GGUF_ROLE_FFN_DOWN};
static const light_gguf_role kDelta[] = {
    LIGHT_GGUF_ROLE_ATTN_NORM, LIGHT_GGUF_ROLE_ATTN_POST_NORM,
    LIGHT_GGUF_ROLE_ATTN_QKV, LIGHT_GGUF_ROLE_ATTN_GATE,
    LIGHT_GGUF_ROLE_SSM_CONV, LIGHT_GGUF_ROLE_SSM_A,
    LIGHT_GGUF_ROLE_SSM_ALPHA, LIGHT_GGUF_ROLE_SSM_BETA,
    LIGHT_GGUF_ROLE_SSM_DT_BIAS, LIGHT_GGUF_ROLE_SSM_NORM,
    LIGHT_GGUF_ROLE_SSM_OUT, LIGHT_GGUF_ROLE_FFN_GATE,
    LIGHT_GGUF_ROLE_FFN_UP, LIGHT_GGUF_ROLE_FFN_DOWN};
static const light_gguf_role kMtp[] = {
    LIGHT_GGUF_ROLE_MTP_EH_PROJ, LIGHT_GGUF_ROLE_MTP_ENORM,
    LIGHT_GGUF_ROLE_MTP_HNORM, LIGHT_GGUF_ROLE_MTP_SHARED_HEAD_NORM};

static void put(light_gguf_inventory *inventory, uint32_t *count,
                uint32_t layer, light_gguf_role role) {
  inventory->tensors[*count].layer = layer;
  inventory->tensors[*count].role = role;
  ++*count;
}

static void valid_inventory(light_gguf_inventory *inventory, uint32_t *count) {
  uint32_t layer;
  uint32_t j;
  *count = 0u;
  put(inventory, count, UINT32_MAX, LIGHT_GGUF_ROLE_TOKEN_EMBEDDING);
  put(inventory, count, UINT32_MAX, LIGHT_GGUF_ROLE_OUTPUT);
  put(inventory, count, UINT32_MAX, LIGHT_GGUF_ROLE_OUTPUT_NORM);
  put(inventory, count, 64u, LIGHT_GGUF_ROLE_MTP_EH_PROJ);
  put(inventory, count, 64u, LIGHT_GGUF_ROLE_MTP_ENORM);
  put(inventory, count, 64u, LIGHT_GGUF_ROLE_MTP_HNORM);
  put(inventory, count, 64u, LIGHT_GGUF_ROLE_MTP_SHARED_HEAD_NORM);
  for (layer = 0u; layer < 64u; ++layer) {
    const light_gguf_role *roles = (layer >= 3u && (layer - 3u) % 4u == 0u)
                                        ? kFull
                                        : kDelta;
    uint32_t role_count = (layer >= 3u && (layer - 3u) % 4u == 0u)
                              ? (uint32_t)(sizeof(kFull) / sizeof(kFull[0]))
                              : (uint32_t)(sizeof(kDelta) / sizeof(kDelta[0]));
    for (j = 0u; j < role_count; ++j) put(inventory, count, layer, roles[j]);
  }
  for (j = 0u; j < sizeof(kFull) / sizeof(kFull[0]); ++j)
    put(inventory, count, 64u, kFull[j]);
}

static int find_tensor(const light_gguf_inventory *inventory, uint32_t count,
                       uint32_t layer, light_gguf_role role) {
  uint32_t i;
  for (i = 0u; i < count; ++i)
    if (inventory->tensors[i].layer == layer && inventory->tensors[i].role == role)
      return (int)i;
  return -1;
}

static void expect_invalid(light_gguf_inventory *inventory, uint32_t count,
                           light_model_plan *output) {
  light_model_plan before = *output;
  inventory->tensor_count = count;
  assert(light_model_plan_compile(output, inventory) == LIGHT_ERR_FORMAT);
  assert(memcmp(&before, output, sizeof(*output)) == 0);
}

int main(void) {
  light_gguf_inventory inventory = {};
  light_gguf_tensor tensors[1200] = {};
  light_model_plan plan;
  uint32_t count;
  int index;
  inventory.tensors = tensors;
  valid_inventory(&inventory, &count);
  inventory.tensor_count = count;
  assert(light_model_plan_compile(&plan, &inventory) == LIGHT_OK);
  assert(plan.transformer_blocks == 64u && plan.mtp_blocks == 1u);
  assert(plan.block[3].kind == LIGHT_MODEL_BLOCK_FULL_ATTN);
  assert(plan.block[4].kind == LIGHT_MODEL_BLOCK_DELTANET);
  assert(plan.block[63].kind == LIGHT_MODEL_BLOCK_FULL_ATTN);
  assert(std::strcmp(light_model_block_kind_string((light_model_block_kind)-1), "unknown") == 0);
  assert(std::strcmp(light_gguf_role_string((light_gguf_role)-1), "unknown") == 0);

  {
    light_gguf_inventory bad = inventory;
    light_gguf_tensor bad_tensors[1200];
    std::memcpy(bad_tensors, tensors, sizeof(tensors));
    bad.tensors = bad_tensors;
    index = find_tensor(&bad, count, UINT32_MAX, LIGHT_GGUF_ROLE_OUTPUT);
    assert(index >= 0);
    bad_tensors[index].role = LIGHT_GGUF_ROLE_UNKNOWN;
    expect_invalid(&bad, count, &plan);

    std::memcpy(bad_tensors, tensors, sizeof(tensors));
    index = find_tensor(&bad, count, 3u, LIGHT_GGUF_ROLE_ATTN_Q);
    assert(index >= 0);
    bad_tensors[index].role = (light_gguf_role)-1;
    expect_invalid(&bad, count, &plan);

    std::memcpy(bad_tensors, tensors, sizeof(tensors));
    index = find_tensor(&bad, count, 4u, LIGHT_GGUF_ROLE_ATTN_QKV);
    assert(index >= 0);
    bad_tensors[index].layer = 65u;
    expect_invalid(&bad, count, &plan);

    std::memcpy(bad_tensors, tensors, sizeof(tensors));
    bad_tensors[count] = bad_tensors[index];
    bad_tensors[count].layer = 3u;
    bad_tensors[count].role = LIGHT_GGUF_ROLE_ATTN_Q;
    expect_invalid(&bad, count + 1u, &plan);

    std::memcpy(bad_tensors, tensors, sizeof(tensors));
    bad_tensors[count].layer = 3u;
    bad_tensors[count].role = LIGHT_GGUF_ROLE_FFN_NORM;
    expect_invalid(&bad, count + 1u, &plan);

    std::memcpy(bad_tensors, tensors, sizeof(tensors));
    bad_tensors[count].layer = 64u;
    bad_tensors[count].role = LIGHT_GGUF_ROLE_FFN_POST_NORM;
    expect_invalid(&bad, count + 1u, &plan);
  }

  light_model_plan_reset(&plan);
  assert(plan.transformer_blocks == 0u && plan.global_index[LIGHT_GGUF_ROLE_OUTPUT] < 0);
  std::puts("light_model_plan=pass");
  return 0;
}