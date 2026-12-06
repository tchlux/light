#include "light_q4k_mmq.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static int fail(const char *what,unsigned c,unsigned i,float got,float want){fprintf(stderr,"%s case=%u i=%u got=%g want=%g\n",what,c,i,got,want);return 1;}
static uint32_t rng(uint32_t *x){*x=*x*1664525u+1013904223u;return *x;}
static float hf(uint16_t h){uint32_t s=((uint32_t)h&0x8000u)<<16,e=((uint32_t)h>>10)&31u,f=(uint32_t)h&1023u,b;float o;if(!e){if(!f)b=s;else{e=113u;while(!(f&1024u)){f<<=1;--e;}b=s|(e<<23)|((f&1023u)<<13);}}else if(e==31u)b=s|0x7f800000u|(f<<13);else b=s|((e+112u)<<23)|(f<<13);memcpy(&o,&b,4);return o;}
static void rsm(unsigned j,const uint8_t*s,uint8_t*d,uint8_t*m){if(j<4u){*d=s[j]&63u;*m=s[j+4u]&63u;}else{*d=(s[j+4u]&15u)|((s[j-4u]>>6)<<4);*m=(s[j+4u]>>4)|((s[j]>>6)<<4);}}
static void ref(const uint8_t*b,float*out){const uint8_t*s=b+4u,*q=b+16u;float d=hf((uint16_t)b[0]|((uint16_t)b[1]<<8)),mn=hf((uint16_t)b[2]|((uint16_t)b[3]<<8));unsigned j,l,is=0,at=0;for(j=0;j<256;j+=64){uint8_t a,am,c,cm;rsm(is,s,&a,&am);rsm(is+1,s,&c,&cm);for(l=0;l<32;l++)out[at++]=(float)(q[l]&15u)*(float)a*d-(float)am*mn;for(l=0;l<32;l++)out[at++]=(float)(q[l]>>4)*(float)c*d-(float)cm*mn;q+=32;is+=2;}}
int main(void){uint8_t b[144],overlap[1024];float got[256],want[256],v[256],dot,rd;uint64_t bytes;uint32_t seed=1u,c,i;const uint16_t hs[]={0x0000u,0x3c00u,0x3800u,0xbc00u,0x0400u,0x7bffu};
 if(light_q4k_matrix_bytes(5120u,17408u,&bytes)!=LIGHT_OK||bytes!=50135040ull)return fail("bytes",0,0,(float)bytes,50135040.0f);
 if(light_q4k_matrix_bytes(1u,255u,&bytes)!=LIGHT_ERR_ARGUMENT)return fail("bad-k",0,0,0,1);
 for(c=0;c<64u;c++){for(i=0;i<144u;i++)b[i]=(uint8_t)rng(&seed);b[0]=(uint8_t)hs[c%6u];b[1]=(uint8_t)(hs[c%6u]>>8);b[2]=(uint8_t)hs[(c+2u)%6u];b[3]=(uint8_t)(hs[(c+2u)%6u]>>8);
  ref(b,want);if(light_q4k_block_dequant(b,got)!=LIGHT_OK)return fail("status",c,0,0,1);
  for(i=0;i<256u;i++){if(fabsf(got[i]-want[i])>0.0001f)return fail("decode",c,i,got[i],want[i]);v[i]=(float)((int)(rng(&seed)%29u)-14);}
  rd=0.0f;for(i=0;i<256u;i++)rd+=want[i]*v[i];if(light_q4k_block_dot_f32(b,v,&dot)!=LIGHT_OK||fabsf(dot-rd)>0.01f)return fail("dot",c,0,dot,rd);
 }
 memset(overlap,0,sizeof(overlap));if(light_q4k_block_dequant(overlap,(float*)overlap)!=LIGHT_ERR_ARGUMENT)return fail("overlap",0,0,0,1);
 return 0;}