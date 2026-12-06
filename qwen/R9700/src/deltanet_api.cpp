#include "light_deltanet.h"
#include "light_stream.h"
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <limits.h>
extern "C" __global__ void light_deltanet_scan_kernel(float*,const float*,const float*,const float*,const float*,const float*,float*,const uint8_t*,uint32_t,uint32_t,uint32_t);
extern "C" __global__ void light_deltanet_scan_grouped_kernel(float*,const float*,const float*,const float*,const float*,const float*,float*,const uint8_t*,uint32_t,uint32_t,uint32_t,int);
extern "C" __global__ void light_deltanet_scan_grouped_strided_kernel(float*,const float*,const float*,const float*,const float*,const float*,float*,uint64_t,uint32_t);
extern "C" __global__ void light_deltanet_step_strided_kernel(float*,const float*,const float*,const float*,const float*,const float*,float*,uint64_t,uint32_t);
extern "C" __global__ void light_deltanet_scan_cols_kernel(float*,const float*,const float*,const float*,const float*,const float*,float*,const uint8_t*,uint32_t,uint32_t,uint32_t);
static int ov(const void *a,uint64_t an,const void *b,uint64_t bn) {
  const uintptr_t ap=(uintptr_t)a,bp=(uintptr_t)b;
  if(!a||!b||an>UINTPTR_MAX-ap||bn>UINTPTR_MAX-bp)return 1;
  return ap<bp+bn&&bp<ap+an;
}
extern "C" light_status light_deltanet_scan_cols(float*out,const float*q,const float*k,const float*v,const float*beta,const float*decay,float*state,const uint8_t*initial,uint32_t batch,uint32_t tokens,uint32_t valid_tokens,void*stream){
  if(!out||!q||!k||!v||!beta||!decay||!state||!initial||batch==0u||batch>8u||tokens==0u||tokens>LIGHT_DELTANET_MAX_T||valid_tokens>tokens)return LIGHT_ERR_ARGUMENT;
  void*args[11]={(void*)&out,(void*)&q,(void*)&k,(void*)&v,(void*)&beta,(void*)&decay,(void*)&state,(void*)&initial,(void*)&batch,(void*)&tokens,(void*)&valid_tokens};
  hipError_t e=hipLaunchKernel((const void*)light_deltanet_scan_cols_kernel,dim3(LIGHT_DELTANET_HEADS,batch,16u),dim3(32u,4u),args,0,(hipStream_t)light_stream_resolve(stream));
  return e==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;
}
extern "C" light_status light_deltanet_scan_grouped(float*out,const float*q,const float*k,const float*v,const float*beta,const float*decay,float*state,const uint8_t*initial,uint32_t batch,uint32_t tokens,uint32_t valid_tokens,void*stream){
  return light_deltanet_scan_grouped_mode(out,q,k,v,beta,decay,state,initial,batch,tokens,valid_tokens,1,stream);
}
extern "C" light_status light_deltanet_scan_grouped_mode(float*out,const float*q,const float*k,const float*v,const float*beta,const float*decay,float*state,const uint8_t*initial,uint32_t batch,uint32_t tokens,uint32_t valid_tokens,int write_state,void*stream){
  if(!out||!q||!k||!v||!beta||!decay||!state||!initial||batch==0u||batch>8u||tokens==0u||tokens>LIGHT_DELTANET_MAX_T||valid_tokens>tokens)return LIGHT_ERR_ARGUMENT;
  void*args[12]={(void*)&out,(void*)&q,(void*)&k,(void*)&v,(void*)&beta,(void*)&decay,(void*)&state,(void*)&initial,(void*)&batch,(void*)&tokens,(void*)&valid_tokens,(void*)&write_state};
  hipError_t e=hipLaunchKernel((const void*)light_deltanet_scan_grouped_kernel,dim3(batch*LIGHT_DELTANET_HEADS,4u),dim3(128u),args,0,(hipStream_t)light_stream_resolve(stream));
  return e==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;
}
extern "C" light_status light_deltanet_scan_grouped_strided(float*out,const float*q,const float*k,const float*v,const float*beta,const float*decay,float*state,uint64_t stride_bytes,uint32_t batch,void*stream){
  if(!out||!q||!k||!v||!beta||!decay||!state||!stride_bytes||(stride_bytes&3u)||batch==0u||batch>8u)return LIGHT_ERR_ARGUMENT;
  uint64_t stride=stride_bytes/4u;
  void*args[9]={(void*)&out,(void*)&q,(void*)&k,(void*)&v,(void*)&beta,(void*)&decay,(void*)&state,(void*)&stride,(void*)&batch};
  static const bool registers = [] {
#ifdef _WIN32
    size_t bytes = 0;
    return getenv_s(&bytes, nullptr, 0, "LIGHT_DISABLE_STRIDED_REGISTERS") == 0 && bytes <= 1;
#else
    const char *value = std::getenv("LIGHT_DISABLE_STRIDED_REGISTERS");
    return !value || !*value;
#endif
  }();
  const void *kernel = registers ? (const void *)light_deltanet_step_strided_kernel :
                                   (const void *)light_deltanet_scan_grouped_strided_kernel;
  hipError_t e = hipLaunchKernel(kernel, dim3(batch*LIGHT_DELTANET_HEADS, registers ? 4u : 1u),
                                  dim3(registers ? 128u : 512u), args, 0,
                                  (hipStream_t)light_stream_resolve(stream));
  return e==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;
}
extern "C" light_status light_deltanet_scan(float*out,const float*q,const float*k,const float*v,
 const float*beta,const float*decay,float*state,const uint8_t*initial,uint32_t batch,
 uint32_t tokens,uint32_t valid_tokens,void*stream) {
  if(!out||!q||!k||!v||!beta||!decay||!state||!initial||
     (batch!=1u&&batch!=4u)||(batch==4u&&tokens!=1u)||tokens==0u||tokens>LIGHT_DELTANET_MAX_T||valid_tokens>tokens)
    return LIGHT_ERR_ARGUMENT;
  if(((uintptr_t)out&3u)||((uintptr_t)q&3u)||((uintptr_t)k&3u)||((uintptr_t)v&3u)||
     ((uintptr_t)beta&3u)||((uintptr_t)decay&3u)||((uintptr_t)state&3u))return LIGHT_ERR_SAFETY;
  const uint64_t n=(uint64_t)batch*tokens*LIGHT_DELTANET_HEADS*LIGHT_DELTANET_VALUE;
  const uint64_t tb=n*sizeof(float), sb=(uint64_t)batch*tokens*LIGHT_DELTANET_HEADS*sizeof(float);
  const uint64_t xb=(uint64_t)batch*LIGHT_DELTANET_STATE_BYTES_PER_ROW, ib=batch*sizeof(uint8_t);
  const void *p[]={out,q,k,v,beta,decay,state,initial};
  const uint64_t z[]={tb,tb,tb,tb,sb,sb,xb,ib};
  for(uint32_t i=0;i<8u;i++)for(uint32_t j=i+1u;j<8u;j++)if(ov(p[i],z[i],p[j],z[j]))return LIGHT_ERR_ARGUMENT;
  void *args[]={&out,&q,&k,&v,&beta,&decay,&state,&initial,&batch,&tokens,&valid_tokens};
  const hipError_t launch_status=hipLaunchKernel((const void *)light_deltanet_scan_kernel,dim3(batch*LIGHT_DELTANET_HEADS),dim3(LIGHT_DELTANET_VALUE),args,0,(hipStream_t)light_stream_resolve(stream));
  return launch_status==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;
}
