#include "light_quant.h"
#include <hip/hip_runtime.h>
extern "C" __global__ void light_fixed_t8_n6144_k5120(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t12_n6144_k5120(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t13_n6144_k5120(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t14_n6144_k5120(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t23_n6144_k5120(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t8_n1024_k5120(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t12_n1024_k5120(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t13_n1024_k5120(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t14_n1024_k5120(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t8_n5120_k6144(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t12_n5120_k6144(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t13_n5120_k6144(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t14_n5120_k6144(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t23_n5120_k6144(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t12_n12288_k5120(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t13_n12288_k5120(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t14_n12288_k5120(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t23_n12288_k5120(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t12_n10240_k5120(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t13_n10240_k5120(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t14_n10240_k5120(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t20_n10240_k5120(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t23_n10240_k5120(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t12_n5120_k17408(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t13_n5120_k17408(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t14_n5120_k17408(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t20_n5120_k17408(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t21_n5120_k17408(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t23_n5120_k17408(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t11_n17408_k5120(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t12_n17408_k5120(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t13_n17408_k5120(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t14_n17408_k5120(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t20_n17408_k5120(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t23_n17408_k5120(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t12_n12288_k5120_compensated(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t13_n12288_k5120_compensated(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t14_n12288_k5120_compensated(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t23_n12288_k5120_compensated(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t12_n10240_k5120_compensated(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t13_n10240_k5120_compensated(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t14_n10240_k5120_compensated(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t20_n10240_k5120_compensated(float*,const uint16_t*,const unsigned char*);
extern "C" __global__ void light_fixed_t23_n10240_k5120_compensated(float*,const uint16_t*,const unsigned char*);
extern "C" light_status light_fixed_wmma_m512(float*out,const uint16_t*x,const void*w,uint32_t type,uint32_t n,uint32_t k,void*stream){
if(type==8u&&n==6144u&&k==5120u){hipLaunchKernelGGL(light_fixed_t8_n6144_k5120,dim3(192u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==12u&&n==6144u&&k==5120u){hipLaunchKernelGGL(light_fixed_t12_n6144_k5120,dim3(192u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==13u&&n==6144u&&k==5120u){hipLaunchKernelGGL(light_fixed_t13_n6144_k5120,dim3(192u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==14u&&n==6144u&&k==5120u){hipLaunchKernelGGL(light_fixed_t14_n6144_k5120,dim3(192u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==23u&&n==6144u&&k==5120u){hipLaunchKernelGGL(light_fixed_t23_n6144_k5120,dim3(192u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==8u&&n==1024u&&k==5120u){hipLaunchKernelGGL(light_fixed_t8_n1024_k5120,dim3(32u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==12u&&n==1024u&&k==5120u){hipLaunchKernelGGL(light_fixed_t12_n1024_k5120,dim3(32u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==13u&&n==1024u&&k==5120u){hipLaunchKernelGGL(light_fixed_t13_n1024_k5120,dim3(32u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==14u&&n==1024u&&k==5120u){hipLaunchKernelGGL(light_fixed_t14_n1024_k5120,dim3(32u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==8u&&n==5120u&&k==6144u){hipLaunchKernelGGL(light_fixed_t8_n5120_k6144,dim3(160u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==12u&&n==5120u&&k==6144u){hipLaunchKernelGGL(light_fixed_t12_n5120_k6144,dim3(160u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==13u&&n==5120u&&k==6144u){hipLaunchKernelGGL(light_fixed_t13_n5120_k6144,dim3(160u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==14u&&n==5120u&&k==6144u){hipLaunchKernelGGL(light_fixed_t14_n5120_k6144,dim3(160u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==23u&&n==5120u&&k==6144u){hipLaunchKernelGGL(light_fixed_t23_n5120_k6144,dim3(160u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==12u&&n==12288u&&k==5120u){hipLaunchKernelGGL(light_fixed_t12_n12288_k5120,dim3(384u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==13u&&n==12288u&&k==5120u){hipLaunchKernelGGL(light_fixed_t13_n12288_k5120,dim3(384u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==14u&&n==12288u&&k==5120u){hipLaunchKernelGGL(light_fixed_t14_n12288_k5120,dim3(384u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==23u&&n==12288u&&k==5120u){hipLaunchKernelGGL(light_fixed_t23_n12288_k5120,dim3(384u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==12u&&n==10240u&&k==5120u){hipLaunchKernelGGL(light_fixed_t12_n10240_k5120,dim3(320u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==13u&&n==10240u&&k==5120u){hipLaunchKernelGGL(light_fixed_t13_n10240_k5120,dim3(320u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==14u&&n==10240u&&k==5120u){hipLaunchKernelGGL(light_fixed_t14_n10240_k5120,dim3(320u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==20u&&n==10240u&&k==5120u){hipLaunchKernelGGL(light_fixed_t20_n10240_k5120,dim3(320u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==23u&&n==10240u&&k==5120u){hipLaunchKernelGGL(light_fixed_t23_n10240_k5120,dim3(320u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==12u&&n==5120u&&k==17408u){hipLaunchKernelGGL(light_fixed_t12_n5120_k17408,dim3(160u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==13u&&n==5120u&&k==17408u){hipLaunchKernelGGL(light_fixed_t13_n5120_k17408,dim3(160u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==14u&&n==5120u&&k==17408u){hipLaunchKernelGGL(light_fixed_t14_n5120_k17408,dim3(160u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==20u&&n==5120u&&k==17408u){hipLaunchKernelGGL(light_fixed_t20_n5120_k17408,dim3(160u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==21u&&n==5120u&&k==17408u){hipLaunchKernelGGL(light_fixed_t21_n5120_k17408,dim3(160u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==23u&&n==5120u&&k==17408u){hipLaunchKernelGGL(light_fixed_t23_n5120_k17408,dim3(160u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==11u&&n==17408u&&k==5120u){hipLaunchKernelGGL(light_fixed_t11_n17408_k5120,dim3(544u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==12u&&n==17408u&&k==5120u){hipLaunchKernelGGL(light_fixed_t12_n17408_k5120,dim3(544u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==13u&&n==17408u&&k==5120u){hipLaunchKernelGGL(light_fixed_t13_n17408_k5120,dim3(544u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==14u&&n==17408u&&k==5120u){hipLaunchKernelGGL(light_fixed_t14_n17408_k5120,dim3(544u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==20u&&n==17408u&&k==5120u){hipLaunchKernelGGL(light_fixed_t20_n17408_k5120,dim3(544u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==23u&&n==17408u&&k==5120u){hipLaunchKernelGGL(light_fixed_t23_n17408_k5120,dim3(544u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
return LIGHT_ERR_ARGUMENT;}
extern "C" light_status light_fixed_wmma_compensated_m512(float*out,const uint16_t*x,const void*w,uint32_t type,uint32_t n,uint32_t k,void*stream){
if(type==12u&&n==12288u&&k==5120u){hipLaunchKernelGGL(light_fixed_t12_n12288_k5120_compensated,dim3(384u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==13u&&n==12288u&&k==5120u){hipLaunchKernelGGL(light_fixed_t13_n12288_k5120_compensated,dim3(384u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==14u&&n==12288u&&k==5120u){hipLaunchKernelGGL(light_fixed_t14_n12288_k5120_compensated,dim3(384u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==23u&&n==12288u&&k==5120u){hipLaunchKernelGGL(light_fixed_t23_n12288_k5120_compensated,dim3(384u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==12u&&n==10240u&&k==5120u){hipLaunchKernelGGL(light_fixed_t12_n10240_k5120_compensated,dim3(320u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==13u&&n==10240u&&k==5120u){hipLaunchKernelGGL(light_fixed_t13_n10240_k5120_compensated,dim3(320u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==14u&&n==10240u&&k==5120u){hipLaunchKernelGGL(light_fixed_t14_n10240_k5120_compensated,dim3(320u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==20u&&n==10240u&&k==5120u){hipLaunchKernelGGL(light_fixed_t20_n10240_k5120_compensated,dim3(320u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
if(type==23u&&n==10240u&&k==5120u){hipLaunchKernelGGL(light_fixed_t23_n10240_k5120_compensated,dim3(320u),dim3(512u),0,(hipStream_t)stream,out,x,(const unsigned char*)w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}
return LIGHT_ERR_ARGUMENT;}
