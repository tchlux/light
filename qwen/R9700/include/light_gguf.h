#ifndef LIGHT_GGUF_H
#define LIGHT_GGUF_H
#include "light.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIGHT_GGUF_MAX_NAME 256u
#define LIGHT_GGUF_MAX_DIMS 8u
typedef enum light_gguf_role { LIGHT_GGUF_ROLE_UNKNOWN=0, LIGHT_GGUF_ROLE_TOKEN_EMBEDDING, LIGHT_GGUF_ROLE_OUTPUT, LIGHT_GGUF_ROLE_OUTPUT_NORM, LIGHT_GGUF_ROLE_ATTN_NORM, LIGHT_GGUF_ROLE_ATTN_Q, LIGHT_GGUF_ROLE_ATTN_K, LIGHT_GGUF_ROLE_ATTN_V, LIGHT_GGUF_ROLE_ATTN_O, LIGHT_GGUF_ROLE_ATTN_QKV, LIGHT_GGUF_ROLE_ATTN_GATE, LIGHT_GGUF_ROLE_DELTANET_QKV, LIGHT_GGUF_ROLE_DELTANET_O, LIGHT_GGUF_ROLE_DELTANET_GATE, LIGHT_GGUF_ROLE_DELTANET_BETA, LIGHT_GGUF_ROLE_DELTANET_ALPHA, LIGHT_GGUF_ROLE_FFN_NORM, LIGHT_GGUF_ROLE_FFN_GATE, LIGHT_GGUF_ROLE_FFN_UP, LIGHT_GGUF_ROLE_FFN_DOWN, LIGHT_GGUF_ROLE_FFN_POST_NORM, LIGHT_GGUF_ROLE_MTP, LIGHT_GGUF_ROLE_ATTN_POST_NORM, LIGHT_GGUF_ROLE_ATTN_Q_NORM, LIGHT_GGUF_ROLE_ATTN_K_NORM, LIGHT_GGUF_ROLE_SSM_CONV, LIGHT_GGUF_ROLE_SSM_A, LIGHT_GGUF_ROLE_SSM_ALPHA, LIGHT_GGUF_ROLE_SSM_BETA, LIGHT_GGUF_ROLE_SSM_DT_BIAS, LIGHT_GGUF_ROLE_SSM_NORM, LIGHT_GGUF_ROLE_SSM_OUT, LIGHT_GGUF_ROLE_MTP_EH_PROJ, LIGHT_GGUF_ROLE_MTP_ENORM, LIGHT_GGUF_ROLE_MTP_HNORM, LIGHT_GGUF_ROLE_MTP_SHARED_HEAD_NORM, LIGHT_GGUF_ROLE_COUNT } light_gguf_role;
typedef struct light_gguf_tensor { char name[LIGHT_GGUF_MAX_NAME]; uint64_t dims[LIGHT_GGUF_MAX_DIMS]; uint32_t n_dims, ggml_type; uint64_t byte_offset, byte_size; uint32_t layer; light_gguf_role role; } light_gguf_tensor;
typedef struct light_gguf_inventory { light_gguf_tensor *tensors; uint64_t tensor_count, metadata_bytes, data_offset, file_bytes; uint32_t alignment, unsupported_types, recognized_roles, rope_dimension_sections[4], rope_dimension_count, metadata_flags; uint32_t block_count, context_length, embedding_length, feed_forward_length, attention_heads, attention_kv_heads, attention_key_length, attention_value_length, nextn_layers, ssm_conv_kernel, ssm_state_size, ssm_group_count, ssm_time_step_rank, ssm_inner_size, full_attention_interval; float rope_freq_base, rms_epsilon; void *internal; } light_gguf_inventory;
light_status light_gguf_inventory_init(light_gguf_inventory*); void light_gguf_inventory_free(light_gguf_inventory*); light_status light_gguf_inventory_load(light_gguf_inventory*,const char*,int); light_status light_gguf_inventory_parse(light_gguf_inventory*,const void*,size_t,uint64_t,int); const light_gguf_tensor* light_gguf_find(const light_gguf_inventory*,const char*); const char* light_gguf_role_string(light_gguf_role);
#ifdef __cplusplus
}
#endif
#endif
