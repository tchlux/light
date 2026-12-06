#include "light_model_plan.h"

#include <stdint.h>
#include <string.h>

static const light_gguf_role kFullRoles[] = {
    LIGHT_GGUF_ROLE_ATTN_NORM, LIGHT_GGUF_ROLE_ATTN_POST_NORM,
    LIGHT_GGUF_ROLE_ATTN_Q, LIGHT_GGUF_ROLE_ATTN_K, LIGHT_GGUF_ROLE_ATTN_V,
    LIGHT_GGUF_ROLE_ATTN_O, LIGHT_GGUF_ROLE_ATTN_Q_NORM,
    LIGHT_GGUF_ROLE_ATTN_K_NORM, LIGHT_GGUF_ROLE_FFN_GATE,
    LIGHT_GGUF_ROLE_FFN_UP, LIGHT_GGUF_ROLE_FFN_DOWN};
static const light_gguf_role kDeltaRoles[] = {
    LIGHT_GGUF_ROLE_ATTN_NORM, LIGHT_GGUF_ROLE_ATTN_POST_NORM,
    LIGHT_GGUF_ROLE_ATTN_QKV, LIGHT_GGUF_ROLE_ATTN_GATE,
    LIGHT_GGUF_ROLE_SSM_CONV, LIGHT_GGUF_ROLE_SSM_A,
    LIGHT_GGUF_ROLE_SSM_ALPHA, LIGHT_GGUF_ROLE_SSM_BETA,
    LIGHT_GGUF_ROLE_SSM_DT_BIAS, LIGHT_GGUF_ROLE_SSM_NORM,
    LIGHT_GGUF_ROLE_SSM_OUT, LIGHT_GGUF_ROLE_FFN_GATE,
    LIGHT_GGUF_ROLE_FFN_UP, LIGHT_GGUF_ROLE_FFN_DOWN};
static const light_gguf_role kMtpRoles[] = {
    LIGHT_GGUF_ROLE_MTP_EH_PROJ, LIGHT_GGUF_ROLE_MTP_ENORM,
    LIGHT_GGUF_ROLE_MTP_HNORM, LIGHT_GGUF_ROLE_MTP_SHARED_HEAD_NORM};

static int role_index(light_gguf_role role, uint32_t *index) {
  int32_t value = (int32_t)role;
  if (!index || value < 0 || value >= (int32_t)LIGHT_GGUF_ROLE_COUNT) return 0;
  *index = (uint32_t)value;
  return 1;
}

static int role_in(const light_gguf_role *roles, uint32_t count,
                   light_gguf_role role) {
  uint32_t i;
  for (i = 0u; i < count; ++i) {
    uint32_t a;
    uint32_t b;
    if (!role_index(roles[i], &a) || !role_index(role, &b)) return 0;
    if (a == b) return 1;
  }
  return 0;
}

static int has_role(const light_model_block *block, light_gguf_role role) {
  uint32_t index;
  if (!block || !role_index(role, &index)) return 0;
  return block->tensor_index[index] >= 0;
}

static int all_roles(const light_model_block *block,
                     const light_gguf_role *roles, uint32_t count) {
  uint32_t i;
  for (i = 0u; i < count; ++i)
    if (!has_role(block, roles[i])) return 0;
  return 1;
}

static int exact_roles(const light_model_block *block,
                       const light_gguf_role *roles, uint32_t count) {
  uint32_t i;
  if (!block) return 0;
  for (i = 1u; i < (uint32_t)LIGHT_GGUF_ROLE_COUNT; ++i) {
    if (block->tensor_index[i] >= 0 &&
        !role_in(roles, count, (light_gguf_role)i)) return 0;
  }
  return 1;
}

static int valid_block(const light_model_block *block,
                       light_model_block_kind expected) {
  const light_gguf_role *roles;
  uint32_t count;
  if (!block || block->kind != expected) return 0;
  roles = expected == LIGHT_MODEL_BLOCK_FULL_ATTN ? kFullRoles : kDeltaRoles;
  count = expected == LIGHT_MODEL_BLOCK_FULL_ATTN
              ? (uint32_t)(sizeof(kFullRoles) / sizeof(kFullRoles[0]))
              : (uint32_t)(sizeof(kDeltaRoles) / sizeof(kDeltaRoles[0]));
  return all_roles(block, roles, count) && exact_roles(block, roles, count);
}

extern "C" void light_model_plan_reset(light_model_plan *plan) {
  uint32_t i;
  uint32_t j;
  if (!plan) return;
  memset(plan, 0, sizeof(*plan));
  for (j = 0u; j < (uint32_t)LIGHT_GGUF_ROLE_COUNT; ++j) {
    plan->global_index[j] = -1;
    plan->mtp_index[j] = -1;
  }
  for (i = 0u; i < 64u; ++i) {
    plan->block[i].layer = i;
    for (j = 0u; j < (uint32_t)LIGHT_GGUF_ROLE_COUNT; ++j)
      plan->block[i].tensor_index[j] = -1;
  }
  plan->mtp_base.layer = 64u;
  plan->mtp_base.kind = LIGHT_MODEL_BLOCK_NONE;
  for (j = 0u; j < (uint32_t)LIGHT_GGUF_ROLE_COUNT; ++j)
    plan->mtp_base.tensor_index[j] = -1;
}

extern "C" light_status light_model_plan_compile(
    light_model_plan *out, const light_gguf_inventory *inventory) {
  light_model_plan next;
  uint64_t k;
  uint32_t layer;
  if (!out || !inventory || !inventory->tensors) return LIGHT_ERR_ARGUMENT;
  light_model_plan_reset(&next);
  for (k = 0ull; k < inventory->tensor_count; ++k) {
    const light_gguf_tensor *tensor = &inventory->tensors[k];
    uint32_t role_value;
    int32_t *slot;
    if (!role_index(tensor->role, &role_value)) return LIGHT_ERR_FORMAT;
    if (k > (uint64_t)INT32_MAX) return LIGHT_ERR_FORMAT;
    if (tensor->layer == UINT32_MAX) {
      if (role_value == (uint32_t)LIGHT_GGUF_ROLE_UNKNOWN) return LIGHT_ERR_FORMAT;
      if (role_value != (uint32_t)LIGHT_GGUF_ROLE_TOKEN_EMBEDDING &&
          role_value != (uint32_t)LIGHT_GGUF_ROLE_OUTPUT &&
          role_value != (uint32_t)LIGHT_GGUF_ROLE_OUTPUT_NORM)
        return LIGHT_ERR_FORMAT;
      slot = &next.global_index[role_value];
    } else if (tensor->layer < 64u) {
      if (role_value == (uint32_t)LIGHT_GGUF_ROLE_UNKNOWN) return LIGHT_ERR_FORMAT;
      slot = &next.block[tensor->layer].tensor_index[role_value];
    } else if (tensor->layer == 64u) {
      if (role_value == (uint32_t)LIGHT_GGUF_ROLE_UNKNOWN) return LIGHT_ERR_FORMAT;
      if (role_value >= (uint32_t)LIGHT_GGUF_ROLE_MTP_EH_PROJ)
        slot = &next.mtp_index[role_value];
      else
        slot = &next.mtp_base.tensor_index[role_value];
    } else {
      return LIGHT_ERR_FORMAT;
    }
    if (*slot >= 0) return LIGHT_ERR_FORMAT;
    *slot = (int32_t)k;
  }
  if (next.global_index[LIGHT_GGUF_ROLE_TOKEN_EMBEDDING] < 0 ||
      next.global_index[LIGHT_GGUF_ROLE_OUTPUT] < 0 ||
      next.global_index[LIGHT_GGUF_ROLE_OUTPUT_NORM] < 0)
    return LIGHT_ERR_FORMAT;
  for (layer = 0u; layer < 64u; ++layer) {
    light_model_block_kind expected = (layer >= 3u && (layer - 3u) % 4u == 0u)
                                          ? LIGHT_MODEL_BLOCK_FULL_ATTN
                                          : LIGHT_MODEL_BLOCK_DELTANET;
    next.block[layer].kind = expected;
    if (!valid_block(&next.block[layer], expected)) return LIGHT_ERR_FORMAT;
    next.transformer_blocks++;
  }
  next.mtp_base.kind = LIGHT_MODEL_BLOCK_FULL_ATTN;
  if (!valid_block(&next.mtp_base, LIGHT_MODEL_BLOCK_FULL_ATTN))
    return LIGHT_ERR_FORMAT;
  for (layer = 0u; layer < (uint32_t)(sizeof(kMtpRoles) / sizeof(kMtpRoles[0]));
       ++layer) {
    uint32_t index;
    if (!role_index(kMtpRoles[layer], &index) || next.mtp_index[index] < 0)
      return LIGHT_ERR_FORMAT;
  }
  next.mtp_blocks = 1u;
  *out = next;
  return LIGHT_OK;
}

extern "C" const char *light_model_block_kind_string(
    light_model_block_kind kind) {
  int32_t value = (int32_t)kind;
  static const char *const names[] = {"none", "full_attention", "deltanet",
                                      "mtp"};
  if (value < 0 || value >= (int32_t)LIGHT_MODEL_BLOCK_MTP + 1) return "unknown";
  return names[(uint32_t)value];
}