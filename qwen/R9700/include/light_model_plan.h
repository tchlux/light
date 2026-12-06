#ifndef LIGHT_MODEL_PLAN_H
#define LIGHT_MODEL_PLAN_H
#include "light_gguf.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIGHT_MODEL_MAX_BLOCKS 65u
typedef enum light_model_block_kind { LIGHT_MODEL_BLOCK_NONE=0, LIGHT_MODEL_BLOCK_FULL_ATTN, LIGHT_MODEL_BLOCK_DELTANET, LIGHT_MODEL_BLOCK_MTP } light_model_block_kind;
typedef struct light_model_block { uint32_t layer; light_model_block_kind kind; int32_t tensor_index[LIGHT_GGUF_ROLE_COUNT]; } light_model_block;
typedef struct light_model_plan { uint32_t transformer_blocks, mtp_blocks; int32_t global_index[LIGHT_GGUF_ROLE_COUNT]; light_model_block block[64]; light_model_block mtp_base; int32_t mtp_index[LIGHT_GGUF_ROLE_COUNT]; } light_model_plan;
void light_model_plan_reset(light_model_plan *plan);
light_status light_model_plan_compile(light_model_plan *plan,const light_gguf_inventory *inventory);
const char *light_model_block_kind_string(light_model_block_kind kind);
#ifdef __cplusplus
}
#endif
#endif