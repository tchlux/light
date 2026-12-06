#include "light_gguf.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
namespace { struct R { const unsigned char *p,*e; bool take(void*d,size_t n){if(n>(size_t)(e-p))return false;if(n)memcpy(d,p,n);p+=n;return true;} bool u32(uint32_t&v){return take(&v,4);} bool u64(uint64_t&v){return take(&v,8);} bool str(char*d,size_t c){uint64_t n;if(!u64(n)||n>=c||n>(uint64_t)(e-p)||!take(d,(size_t)n))return false;d[n]=0;return true;} }; static uint64_t alignup(uint64_t x,uint32_t a){uint64_t r=x%a;return r?x+(a-r):x;} static uint64_t typebytes(uint32_t t,uint64_t e){uint64_t b=0,n=1;switch(t){case 0:b=4;break;case 1:b=2;break;case 2:b=18;n=32;break;case 3:b=20;n=32;break;case 6:b=22;n=32;break;case 7:b=24;n=32;break;case 8:b=34;n=32;break;case 9:b=36;n=32;break;case 10:b=84;n=256;break;case 11:b=110;n=256;break;case 12:b=144;n=256;break;case 13:b=176;n=256;break;case 14:b=210;n=256;break;case 15:b=292;n=256;break;case 16:b=66;n=256;break;case 17:b=74;n=256;break;case 18:b=98;n=256;break;case 19:b=50;n=256;break;case 20:b=18;n=32;break;case 21:b=110;n=256;break;case 22:b=82;n=256;break;case 23:b=136;n=256;break;case 24:b=1;break;case 25:b=2;break;case 26:b=4;break;case 27:b=8;break;default:return 0;}if(e%n)return 0;return (e/n)*b;} static light_gguf_role maprole(const char*n,uint32_t*l){*l=UINT32_MAX;const char*p=n;if(!strncmp(n,"blk.",4)){char*q=0;unsigned long v=strtoul(n+4,&q,10);if(q==n+4||v>UINT32_MAX)return LIGHT_GGUF_ROLE_UNKNOWN;*l=(uint32_t)v;p=strchr(q,'.');if(!p)return LIGHT_GGUF_ROLE_UNKNOWN;++p;}if(!strcmp(n,"token_embd.weight"))return LIGHT_GGUF_ROLE_TOKEN_EMBEDDING;if(!strcmp(n,"output.weight"))return LIGHT_GGUF_ROLE_OUTPUT;if(!strcmp(n,"output_norm.weight"))return LIGHT_GGUF_ROLE_OUTPUT_NORM; if(!strcmp(p,"attn_norm.weight"))return LIGHT_GGUF_ROLE_ATTN_NORM;if(!strcmp(p,"post_attention_norm.weight"))return LIGHT_GGUF_ROLE_ATTN_POST_NORM;if(!strcmp(p,"attn_q_norm.weight"))return LIGHT_GGUF_ROLE_ATTN_Q_NORM;if(!strcmp(p,"attn_k_norm.weight"))return LIGHT_GGUF_ROLE_ATTN_K_NORM;if(!strcmp(p,"attn_q.weight"))return LIGHT_GGUF_ROLE_ATTN_Q;if(!strcmp(p,"attn_k.weight"))return LIGHT_GGUF_ROLE_ATTN_K;if(!strcmp(p,"attn_v.weight"))return LIGHT_GGUF_ROLE_ATTN_V;if(!strcmp(p,"attn_output.weight"))return LIGHT_GGUF_ROLE_ATTN_O;if(!strcmp(p,"attn_qkv.weight"))return LIGHT_GGUF_ROLE_ATTN_QKV;if(!strcmp(p,"attn_gate.weight"))return LIGHT_GGUF_ROLE_ATTN_GATE;if(!strcmp(p,"attn_qkvz.weight"))return LIGHT_GGUF_ROLE_DELTANET_QKV;if(!strcmp(p,"attn_oz.weight"))return LIGHT_GGUF_ROLE_DELTANET_O;if(!strcmp(p,"attn_gatez.weight"))return LIGHT_GGUF_ROLE_DELTANET_GATE;if(!strcmp(p,"attn_b.weight"))return LIGHT_GGUF_ROLE_DELTANET_BETA;if(!strcmp(p,"attn_a.weight"))return LIGHT_GGUF_ROLE_DELTANET_ALPHA;if(!strcmp(p,"ffn_norm.weight"))return LIGHT_GGUF_ROLE_FFN_NORM;if(!strcmp(p,"ffn_gate.weight"))return LIGHT_GGUF_ROLE_FFN_GATE;if(!strcmp(p,"ffn_up.weight"))return LIGHT_GGUF_ROLE_FFN_UP;if(!strcmp(p,"ffn_down.weight"))return LIGHT_GGUF_ROLE_FFN_DOWN;if(!strcmp(p,"ffn_post_norm.weight"))return LIGHT_GGUF_ROLE_FFN_POST_NORM;if(!strcmp(p,"ssm_conv1d.weight"))return LIGHT_GGUF_ROLE_SSM_CONV;if(!strcmp(p,"ssm_a"))return LIGHT_GGUF_ROLE_SSM_A;if(!strcmp(p,"ssm_alpha.weight"))return LIGHT_GGUF_ROLE_SSM_ALPHA;if(!strcmp(p,"ssm_beta.weight"))return LIGHT_GGUF_ROLE_SSM_BETA;if(!strcmp(p,"ssm_dt.bias"))return LIGHT_GGUF_ROLE_SSM_DT_BIAS;if(!strcmp(p,"ssm_norm.weight"))return LIGHT_GGUF_ROLE_SSM_NORM;if(!strcmp(p,"ssm_out.weight"))return LIGHT_GGUF_ROLE_SSM_OUT;if(!strcmp(p,"nextn.eh_proj.weight"))return LIGHT_GGUF_ROLE_MTP_EH_PROJ;if(!strcmp(p,"nextn.enorm.weight"))return LIGHT_GGUF_ROLE_MTP_ENORM;if(!strcmp(p,"nextn.hnorm.weight"))return LIGHT_GGUF_ROLE_MTP_HNORM;if(!strcmp(p,"nextn.shared_head_norm.weight"))return LIGHT_GGUF_ROLE_MTP_SHARED_HEAD_NORM;return LIGHT_GGUF_ROLE_UNKNOWN;} }
extern "C" light_status light_gguf_inventory_init(light_gguf_inventory*i){if(!i)return LIGHT_ERR_ARGUMENT;memset(i,0,sizeof(*i));i->alignment=32;return LIGHT_OK;} extern "C" void light_gguf_inventory_free(light_gguf_inventory*i){if(i){free(i->tensors);memset(i,0,sizeof(*i));}}
extern "C" light_status light_gguf_inventory_parse(light_gguf_inventory*i,const void*d,size_t n,uint64_t fb,int req){if(!i||!d)return LIGHT_ERR_ARGUMENT;light_gguf_inventory_free(i);light_gguf_inventory_init(i);R r{(const unsigned char*)d,(const unsigned char*)d+n};uint32_t m,v;uint64_t nt,nk;if(!r.u32(m)||!r.u32(v)||!r.u64(nt)||!r.u64(nk)||m!=0x46554747u||v!=3||nt>100000)return LIGHT_ERR_FORMAT;i->file_bytes=fb;i->tensors=(light_gguf_tensor*)calloc((size_t)nt,sizeof(*i->tensors));if(nt&&!i->tensors)return LIGHT_ERR_NOMEM;i->tensor_count=nt;for(uint64_t k=0;k<nk;k++){
  char key[256];uint32_t t;uint64_t q=0,c;uint32_t et;size_t es;
  if(!r.str(key,256)||!r.u32(t))return LIGHT_ERR_FORMAT;
  if(t==8){uint64_t n;if(!r.u64(n)||n>(uint64_t)(r.e-r.p))return LIGHT_ERR_FORMAT;r.p+=(size_t)n;continue;}
  if (t == 9) {
    if (!r.u32(et) || !r.u64(c) || c > 1000000) return LIGHT_ERR_FORMAT;
    if (!strcmp(key, "qwen35.rope.dimension_sections")) {
      uint32_t a;
      if ((et != 4u && et != 5u) || c < 4u) return LIGHT_ERR_FORMAT;
      for (uint32_t z = 0u; z < 4u; ++z) {
        if (!r.u32(a)) return LIGHT_ERR_FORMAT;
        i->rope_dimension_sections[z] = a;
      }
      if (c > 4u) {
        uint64_t tail = c - 4u;
        if (tail > (uint64_t)(r.e - r.p) / 4u) return LIGHT_ERR_FORMAT;
        r.p += (size_t)(tail * 4u);
      }
      i->metadata_flags |= 1u;
      continue;
    }    if(et==8){for(uint64_t j=0;j<c;j++){uint64_t n;if(!r.u64(n)||n>(uint64_t)(r.e-r.p))return LIGHT_ERR_FORMAT;r.p+=(size_t)n;}continue;}
    switch(et){case 0:case 1:case 7:es=1;break;case 2:case 3:es=2;break;case 4:case 5:case 6:es=4;break;case 10:case 11:case 12:es=8;break;default:return LIGHT_ERR_UNSUPPORTED;}
    if(c>SIZE_MAX/es||(uint64_t)(r.e-r.p)<c*es)return LIGHT_ERR_FORMAT;
    r.p+=(size_t)(c*es);
    continue;
  }
  switch(t){case 0:case 1:case 7:es=1;break;case 2:case 3:es=2;break;case 4:case 5:case 6:es=4;break;case 10:case 11:case 12:es=8;break;default:return LIGHT_ERR_UNSUPPORTED;}
  if(!r.take(&q,es))return LIGHT_ERR_FORMAT;
  if (!strcmp(key, "general.alignment") && t == 4 && q >= 1 && q <= 4096 &&
      (q & (q - 1)) == 0)
    i->alignment = (uint32_t)q;
  if (!strcmp(key, "qwen35.rope.dimension_count") && t == 4) {
    i->rope_dimension_count = (uint32_t)q;
    i->metadata_flags |= 2u;
  }
  if (!strcmp(key, "qwen35.rope.freq_base") && t == 6) {
    uint32_t u = (uint32_t)q;
    memcpy(&i->rope_freq_base, &u, 4);
    i->metadata_flags |= 4u;
  }
  if (!strcmp(key, "qwen35.attention.layer_norm_rms_epsilon") && t == 6) {
    uint32_t u = (uint32_t)q;
    memcpy(&i->rms_epsilon, &u, 4);
    i->metadata_flags |= 8u;
  }
  if(t==4){uint32_t v=(uint32_t)q;
    if(!strcmp(key,"qwen35.block_count"))i->block_count=v;
    else if(!strcmp(key,"qwen35.context_length"))i->context_length=v;
    else if(!strcmp(key,"qwen35.embedding_length"))i->embedding_length=v;
    else if(!strcmp(key,"qwen35.feed_forward_length"))i->feed_forward_length=v;
    else if(!strcmp(key,"qwen35.attention.head_count"))i->attention_heads=v;
    else if(!strcmp(key,"qwen35.attention.head_count_kv"))i->attention_kv_heads=v;
    else if(!strcmp(key,"qwen35.attention.key_length"))i->attention_key_length=v;
    else if(!strcmp(key,"qwen35.attention.value_length"))i->attention_value_length=v;
    else if(!strcmp(key,"qwen35.nextn_predict_layers"))i->nextn_layers=v;
    else if(!strcmp(key,"qwen35.ssm.conv_kernel"))i->ssm_conv_kernel=v;
    else if(!strcmp(key,"qwen35.ssm.state_size"))i->ssm_state_size=v;
    else if(!strcmp(key,"qwen35.ssm.group_count"))i->ssm_group_count=v;
    else if(!strcmp(key,"qwen35.ssm.time_step_rank"))i->ssm_time_step_rank=v;
    else if(!strcmp(key,"qwen35.ssm.inner_size"))i->ssm_inner_size=v;
    else if(!strcmp(key,"qwen35.full_attention_interval"))i->full_attention_interval=v;
  }
#if defined(LIGHT_GGUF_TRACE)
  fprintf(stderr,"light_kv %llu %s %u %llu\\n",(unsigned long long)k,key,(unsigned)t,(unsigned long long)(r.p-(const unsigned char*)d));
#endif
}i->metadata_bytes=(uint64_t)(r.p-(const unsigned char*)d);i->data_offset=alignup(i->metadata_bytes,i->alignment);for(uint64_t k=0;k<nt;k++){light_gguf_tensor*x=&i->tensors[k];uint32_t nd;if(!r.str(x->name,256)||!r.u32(nd)||nd>LIGHT_GGUF_MAX_DIMS)return LIGHT_ERR_FORMAT;x->n_dims=nd;uint64_t e=1;for(uint32_t j=0;j<nd;j++){if(!r.u64(x->dims[j])||!x->dims[j]||e>UINT64_MAX/x->dims[j])return LIGHT_ERR_FORMAT;e*=x->dims[j];}if(!r.u32(x->ggml_type)||!r.u64(x->byte_offset))return LIGHT_ERR_FORMAT;uint64_t b=typebytes(x->ggml_type,e);if(!b){i->unsupported_types++;continue;}if(x->byte_offset>UINT64_MAX-i->data_offset)return LIGHT_ERR_FORMAT;x->byte_size=b;x->byte_offset+=i->data_offset;if(x->byte_offset>fb||x->byte_size>fb-x->byte_offset)return LIGHT_ERR_FORMAT;x->role=maprole(x->name,&x->layer);if(x->role!=LIGHT_GGUF_ROLE_UNKNOWN)i->recognized_roles++;}{
  uint64_t old_offset=i->data_offset;
  uint64_t new_offset=alignup((uint64_t)(r.p-(const unsigned char*)d),i->alignment);
  if(new_offset<old_offset)return LIGHT_ERR_FORMAT;
  i->metadata_bytes=(uint64_t)(r.p-(const unsigned char*)d);i->data_offset=new_offset;
  for(uint64_t j=0;j<nt;j++)if(i->tensors[j].byte_size){
    if(i->tensors[j].byte_offset<old_offset)return LIGHT_ERR_FORMAT;
    if(i->tensors[j].byte_offset>UINT64_MAX-(new_offset-old_offset))return LIGHT_ERR_FORMAT;
    i->tensors[j].byte_offset+=new_offset-old_offset;
    if(i->tensors[j].byte_offset>fb||i->tensors[j].byte_size>fb-i->tensors[j].byte_offset)return LIGHT_ERR_FORMAT;
  }
}if(req&&(i->metadata_flags&15u)!=15u)return LIGHT_ERR_FORMAT;if(req&&(i->rope_dimension_count!=64u||i->rope_freq_base!=10000000.0f||i->rms_epsilon!=1.0e-6f))return LIGHT_ERR_UNSUPPORTED;if(req&&(i->block_count!=65u||i->context_length!=262144u||i->embedding_length!=5120u||i->feed_forward_length!=17408u||i->attention_heads!=24u||i->attention_kv_heads!=4u||i->attention_key_length!=256u||i->attention_value_length!=256u||i->nextn_layers!=1u||i->ssm_conv_kernel!=4u||i->ssm_state_size!=128u||i->ssm_group_count!=16u||i->ssm_time_step_rank!=48u||i->ssm_inner_size!=6144u||i->full_attention_interval!=4u))return LIGHT_ERR_UNSUPPORTED;if(req&&(nt!=866||i->recognized_roles<nt))return LIGHT_ERR_UNSUPPORTED;return LIGHT_OK;}
extern "C" light_status light_gguf_inventory_load(light_gguf_inventory*i,const char*p,int req){
  FILE*f; int64_t z; uint64_t fb; size_t cap,got; unsigned char*b; light_status s=LIGHT_ERR_FORMAT;
  if(!i||!p)return LIGHT_ERR_ARGUMENT;
  #if defined(_WIN32)
  if(fopen_s(&f,p,"rb")!=0||!f)return LIGHT_ERR_IO;
#else
  f=fopen(p,"rb");if(!f)return LIGHT_ERR_IO;
#endif
  #if defined(_WIN32)
  if(_fseeki64(f,0,SEEK_END)!=0||(z=_ftelli64(f))<0){fclose(f);return LIGHT_ERR_IO;}
#else
  if(fseek(f,0,SEEK_END)!=0||(z=ftell(f))<0){fclose(f);return LIGHT_ERR_IO;}
#endif
  fb=(uint64_t)z; cap=1024u*1024u;if(fb<cap)cap=(size_t)fb;
  if(!cap){fclose(f);return LIGHT_ERR_FORMAT;}
  for(;;){
    b=(unsigned char*)malloc(cap);if(!b){fclose(f);return LIGHT_ERR_NOMEM;}
    #if defined(_WIN32)
    if(_fseeki64(f,0,SEEK_SET)!=0){free(b);fclose(f);return LIGHT_ERR_IO;}
#else
    if(fseek(f,0,SEEK_SET)!=0){free(b);fclose(f);return LIGHT_ERR_IO;}
#endif
    got=fread(b,1,cap,f);if(got!=cap&&ferror(f)){free(b);fclose(f);return LIGHT_ERR_IO;}
    s=light_gguf_inventory_parse(i,b,got,fb,req);free(b);
    if(s!=LIGHT_ERR_FORMAT||cap==(size_t)fb||cap>=64u*1024u*1024u)break;
    if(cap>(size_t)fb/2u)cap=(size_t)fb;else cap*=2u;
  }
  fclose(f);return s;
}extern "C" const light_gguf_tensor*light_gguf_find(const light_gguf_inventory*i,const char*n){if(!i||!n)return 0;for(uint64_t k=0;k<i->tensor_count;k++)if(!strcmp(i->tensors[k].name,n))return &i->tensors[k];return 0;} extern "C" const char *light_gguf_role_string(light_gguf_role role) {
  static const char *const names[] = {
      "unknown", "token_embedding", "output", "output_norm", "attn_norm",
      "attn_q", "attn_k", "attn_v", "attn_o", "attn_qkv", "attn_gate",
      "deltanet_qkv", "deltanet_o", "deltanet_gate", "deltanet_beta",
      "deltanet_alpha", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down",
      "ffn_post_norm", "mtp", "attn_post_norm", "attn_q_norm", "attn_k_norm",
      "ssm_conv", "ssm_a", "ssm_alpha", "ssm_beta", "ssm_dt_bias",
      "ssm_norm", "ssm_out", "mtp_eh_proj", "mtp_enorm", "mtp_hnorm",
      "mtp_shared_head_norm"};
  int32_t value = (int32_t)role;
  if (value < 0 || value >= (int32_t)LIGHT_GGUF_ROLE_COUNT) return "unknown";
  return names[(uint32_t)value];
}
