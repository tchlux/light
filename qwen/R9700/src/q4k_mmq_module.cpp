#include "light_q4k_mmq.h"
#include <hip/hip_runtime.h>
#include <stdint.h>
struct light_q4k_mmq_m512 { hipModule_t module; hipFunction_t function; };
static int ranges_overlap(const void *a,uint64_t an,const void *b,uint64_t bn) {
  uintptr_t ap=(uintptr_t)a,bp=(uintptr_t)b;
  if(ap>UINTPTR_MAX-an||bp>UINTPTR_MAX-bn)return 1;
  return ap<bp+bn&&bp<ap+an;
}
extern "C" light_status light_q4k_mmq_m512_create(light_q4k_mmq_m512 **out,const char *path) {
  light_q4k_mmq_m512 *m; hipError_t e;
  if(!out||!path)return LIGHT_ERR_ARGUMENT; *out=0;
  m=(light_q4k_mmq_m512 *)malloc(sizeof(*m)); if(!m)return LIGHT_ERR_NOMEM;
  m->module=0;m->function=0;e=hipModuleLoad(&m->module,path);
  if(e!=hipSuccess){free(m);return LIGHT_ERR_IO;}
  e=hipModuleGetFunction(&m->function,m->module,"lucebox_q4_k_m512_n5120_k17408");
  if(e!=hipSuccess){(void)hipModuleUnload(m->module);free(m);return LIGHT_ERR_FORMAT;}
  *out=m;return LIGHT_OK;
}
extern "C" void light_q4k_mmq_m512_destroy(light_q4k_mmq_m512 *m) {
  if(!m)return; if(m->module)(void)hipModuleUnload(m->module); free(m);
}
extern "C" light_status light_q4k_mmq_m512_launch(light_q4k_mmq_m512 *m,float *out,const void *weights,const void *packed,void *stream) {
  void *args[3]; hipError_t e;
  if(!m||!m->function||!out||!weights||!packed)return LIGHT_ERR_ARGUMENT;
  if(((uintptr_t)out&3u)||((uintptr_t)weights&3u)||((uintptr_t)packed&3u))return LIGHT_ERR_SAFETY;
  if(ranges_overlap(out,LIGHT_Q4K_M512_OUTPUT_BYTES,weights,LIGHT_Q4K_M512_WEIGHT_BYTES)||ranges_overlap(out,LIGHT_Q4K_M512_OUTPUT_BYTES,packed,LIGHT_Q4K_M512_PACKED_BYTES)||ranges_overlap(weights,LIGHT_Q4K_M512_WEIGHT_BYTES,packed,LIGHT_Q4K_M512_PACKED_BYTES))return LIGHT_ERR_ARGUMENT;
  args[0]=&out;args[1]=(void *)&weights;args[2]=(void *)&packed;
  e=hipModuleLaunchKernel(m->function,40u,4u,1u,32u,8u,1u,58880u,(hipStream_t)stream,args,0);
  return e==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;
}