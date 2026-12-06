#ifndef LIGHT_Q8KV_H
#define LIGHT_Q8KV_H
#include "light.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIGHT_Q8KV_HEADS 24u
#define LIGHT_Q8KV_KV_HEADS 4u
#define LIGHT_Q8KV_DIM 256u
#define LIGHT_Q8KV_GROUP 32u
#define LIGHT_Q8KV_GROUPS 8u
uint32_t light_q8kv_head_for_query(uint32_t query_head);
light_status light_q8kv_validate(uint32_t query_head,uint32_t kv_head,uint32_t dim_index,uint32_t position,uint32_t batches,uint32_t context);
light_status light_q8kv_capacity(uint32_t batches,uint32_t context,uint64_t *cache_bytes,uint64_t *scale_bytes);
light_status light_q8kv_cache_index_checked(uint32_t kv,uint32_t batch,uint32_t kv_head,uint32_t position,uint32_t dim_index,uint32_t batches,uint32_t context,uint64_t *index);
light_status light_q8kv_scale_index_checked(uint32_t kv,uint32_t batch,uint32_t kv_head,uint32_t position,uint32_t group,uint32_t batches,uint32_t context,uint64_t *index);
uint64_t light_q8kv_cache_index(uint32_t kv,uint32_t batch,uint32_t kv_head,uint32_t position,uint32_t dimension,uint32_t batches,uint32_t context);
uint64_t light_q8kv_scale_index(uint32_t kv,uint32_t batch,uint32_t kv_head,uint32_t position,uint32_t group,uint32_t batches,uint32_t context);
#ifdef __cplusplus
}
#endif
#endif
