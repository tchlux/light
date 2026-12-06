#include <hip/hip_runtime.h>
#include "light_ffn.h"
#include <cstdio>
#include <vector>
#include <cmath>
int main(){
 void *dg=0,*du=0,*doo=0; hipStream_t s=0;
 if(hipMalloc(&dg,LIGHT_FFN_IN_BYTES)||hipMalloc(&du,LIGHT_FFN_IN_BYTES)||hipMalloc(&doo,LIGHT_FFN_OUT_BYTES)||hipStreamCreateWithFlags(&s,hipStreamNonBlocking)) return 1;
 std::vector<float> g(LIGHT_FFN_ELEMENTS,1.0f),u(LIGHT_FFN_ELEMENTS,2.0f); std::vector<unsigned short> o(LIGHT_FFN_ELEMENTS);
 if(hipMemcpyAsync(dg,g.data(),LIGHT_FFN_IN_BYTES,hipMemcpyHostToDevice,s)||hipMemcpyAsync(du,u.data(),LIGHT_FFN_IN_BYTES,hipMemcpyHostToDevice,s)) return 2;
 if(light_ffn_silu_mul_m512((uint16_t*)doo,(const float*)dg,(const float*)du,(void*)s)!=LIGHT_OK) return 3;
 if(hipMemcpyAsync(o.data(),doo,LIGHT_FFN_OUT_BYTES,hipMemcpyDeviceToHost,s)||hipStreamSynchronize(s)) return 4;
 _Float16 h=(_Float16)(2.0f/(1.0f+expf(-1.0f))); unsigned short want=__builtin_bit_cast(unsigned short,h);
 for(size_t i=0;i<LIGHT_FFN_ELEMENTS;i++) if(o[i]!=want){std::printf("bad %zu %04x %04x\n",i,o[i],want);return 5;}
 if(light_ffn_silu_mul_m512(nullptr,(const float*)dg,(const float*)du,nullptr)!=LIGHT_ERR_ARGUMENT) return 6;
 if(hipFree(dg)||hipFree(du)||hipFree(doo)||hipStreamDestroy(s)) return 7;std::puts("pass all 8912896");return 0;
}