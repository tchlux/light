#ifndef LIGHT_PROFILE_H
#define LIGHT_PROFILE_H
#include "light.h"
#include <stdio.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LIGHT_PROFILE_LABEL_CAP 48u
typedef enum light_profile_phase { LIGHT_PROFILE_PREFILL=1, LIGHT_PROFILE_DECODE=2 } light_profile_phase;
typedef enum light_profile_role { LIGHT_PROFILE_ROLE_EMBED=1, LIGHT_PROFILE_ROLE_ATTN=2, LIGHT_PROFILE_ROLE_PROJECTION=3, LIGHT_PROFILE_ROLE_MLP=4, LIGHT_PROFILE_ROLE_RECURRENT=5, LIGHT_PROFILE_ROLE_NORM=6, LIGHT_PROFILE_ROLE_SAMPLE=7, LIGHT_PROFILE_ROLE_OTHER=8 } light_profile_role;
typedef struct light_profile_label { char data[LIGHT_PROFILE_LABEL_CAP]; uint8_t length; } light_profile_label;
typedef struct light_profile_event { uint64_t request_id, sequence, duration_ns; uint32_t layer,input_tokens,context_tokens,grid_x,grid_y,grid_z,block_x,block_y,block_z,shared_bytes; light_profile_phase phase; light_profile_role role; light_profile_label op,tensor,quant,kernel; } light_profile_event;
typedef struct light_profile_validity { uint64_t malformed,zero_duration,sequence_error,dropped,overflow,post_finalize,write_error,expected,recorded; uint32_t finalized,valid; } light_profile_validity;
typedef struct light_profile { light_profile_event *events; uint64_t request_id,expected,count,next_sequence,total_duration_ns; uint32_t capacity,sealed,write_attempted,terminal_emitted; light_profile_validity validity,final_snapshot; } light_profile;
typedef struct light_profile_group { light_profile_event key; uint64_t count,total_ns,p50_ns,p95_ns; } light_profile_group;
light_status light_profile_label_set(light_profile_label *out,const char *text,uint32_t length);
light_status light_profile_init(light_profile *profile,light_profile_event *events,uint32_t capacity,uint64_t request_id,uint64_t expected);
light_status light_profile_record(light_profile *profile,const light_profile_event *event);
light_status light_profile_finalize(light_profile *profile,const light_profile_validity **out_validity);
light_status light_profile_aggregate(const light_profile *profile,light_profile_group *groups,uint32_t group_capacity,uint32_t *out_groups,uint64_t *duration_scratch,uint32_t scratch_capacity);
light_status light_profile_write_jsonl(light_profile *profile,FILE *stream);
#ifdef __cplusplus
}
#endif
#endif
