#include "light_q4k_mmq.h"
#include <string.h>
static float f16(uint16_t h) {
  uint32_t sign=((uint32_t)h&0x8000u)<<16, exp=((uint32_t)h>>10)&31u, frac=(uint32_t)h&1023u, bits; float out;
  if (exp==0u) { if (!frac) bits=sign; else { exp=113u; while (!(frac&1024u)) { frac<<=1; --exp; } bits=sign|(exp<<23)|((frac&1023u)<<13); } }
  else if (exp==31u) bits=sign|0x7f800000u|(frac<<13); else bits=sign|((exp+112u)<<23)|(frac<<13);
  memcpy(&out,&bits,sizeof(out)); return out;
}
static int overlaps(const void *a,uint64_t an,const void *b,uint64_t bn) {
  uintptr_t ap=(uintptr_t)a,bp=(uintptr_t)b;
  if (ap>UINTPTR_MAX-an || bp>UINTPTR_MAX-bn) return 1;
  return ap<bp+bn && bp<ap+an;
}
static void sm(uint32_t j,const uint8_t s[12],uint8_t *d,uint8_t *m) {
  if (j<4u) { *d=s[j]&63u; *m=s[j+4u]&63u; } else { *d=(s[j+4u]&15u)|((s[j-4u]>>6)<<4); *m=(s[j+4u]>>4)|((s[j]>>6)<<4); }
}
extern "C" light_status light_q4k_matrix_bytes(uint32_t n,uint32_t k,uint64_t *out) {
  uint64_t blocks; if (!out||!n||!k||(k%LIGHT_Q4K_VALUES)) return LIGHT_ERR_ARGUMENT;
  blocks=(uint64_t)n*(uint64_t)(k/LIGHT_Q4K_VALUES); if (blocks>UINT64_MAX/LIGHT_Q4K_BLOCK_BYTES) return LIGHT_ERR_SAFETY; *out=blocks*LIGHT_Q4K_BLOCK_BYTES; return LIGHT_OK;
}
extern "C" light_status light_q4k_block_dequant(const uint8_t b[LIGHT_Q4K_BLOCK_BYTES],float out[LIGHT_Q4K_VALUES]) {
  const uint8_t *s,*q; float d,mn; uint32_t j,l,is=0u,at=0u; if (!b||!out) return LIGHT_ERR_ARGUMENT;
  if (overlaps(b,LIGHT_Q4K_BLOCK_BYTES,out,(uint64_t)LIGHT_Q4K_VALUES*sizeof(float))) return LIGHT_ERR_ARGUMENT;
  d=f16((uint16_t)b[0]|((uint16_t)b[1]<<8)); mn=f16((uint16_t)b[2]|((uint16_t)b[3]<<8)); s=b+4u; q=b+16u;
  for(j=0;j<LIGHT_Q4K_VALUES;j+=64u) {
    uint8_t d1,m1,d2,m2; sm(is,s,&d1,&m1); sm(is+1u,s,&d2,&m2);
    for(l=0;l<32u;l++) { out[at++]=d*(float)d1*(float)(q[l]&15u)-mn*(float)m1; }
    for(l=0;l<32u;l++) { out[at++]=d*(float)d2*(float)(q[l]>>4)-mn*(float)m2; }
    q+=32u; is+=2u;
  }
  return LIGHT_OK;
}
extern "C" light_status light_q4k_block_dot_f32(const uint8_t b[LIGHT_Q4K_BLOCK_BYTES],const float v[LIGHT_Q4K_VALUES],float *out) {
  float decoded[LIGHT_Q4K_VALUES], sum=0.0f; uint32_t i; light_status st; if (!v||!out) return LIGHT_ERR_ARGUMENT;
  st=light_q4k_block_dequant(b,decoded); if(st!=LIGHT_OK)return st;
  for(i=0;i<LIGHT_Q4K_VALUES;i++) { sum+=decoded[i]*v[i]; }
  *out=sum; return LIGHT_OK;
}