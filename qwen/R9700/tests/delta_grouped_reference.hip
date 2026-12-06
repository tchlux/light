// Original global-state implementation, retained only as a numerical oracle.
#include <hip/hip_runtime.h>
constexpr uint32_t DN_H=48u, DN_K=128u, DN_V=128u;
extern "C" __global__ __launch_bounds__(512,1)
void reference_delta_grouped(float *__restrict__ out,const float *__restrict__ q,
 const float *__restrict__ k,const float *__restrict__ v,const float *__restrict__ beta,
 const float *__restrict__ decay,float *__restrict__ state,const uint8_t *__restrict__ initial,
 uint32_t batch,uint32_t tokens,uint32_t valid_tokens) {
  __shared__ float prediction_partial[4u*DN_V];
  __shared__ float result_partial[4u*DN_V];
  __shared__ float deltas[DN_V];
  const uint32_t bh=blockIdx.x,b=bh/DN_H,h=bh-b*DN_H,g=h%16u;
  const uint32_t wave=threadIdx.x>>5,lane=threadIdx.x&31u,part=wave&3u,
                 row=(wave>>2)*32u+lane,c0=part*32u;
  if(b>=batch)return;
  const uint64_t sh=((uint64_t)b*DN_H+h)*DN_K*DN_V;
  if(initial[b])for(uint32_t j=0;j<32u;j++)state[sh+(uint64_t)(c0+j)*DN_V+row]=0.0f;
  for(uint32_t t=0;t<tokens;t++){
    const uint64_t voff=((uint64_t)b*tokens+t)*DN_H*DN_V+(uint64_t)h*DN_V;
    if(t<valid_tokens){const uint64_t qoff=((uint64_t)b*tokens+t)*16u*DN_K+(uint64_t)g*DN_K,soff=((uint64_t)b*tokens+t)*DN_H+h;const float bt=beta[soff],dt=decay[soff];float prediction=0.0f;
      for(uint32_t j=0;j<32u;j++){uint32_t c=c0+j;uint64_t ix=sh+(uint64_t)c*DN_V+row;float old=state[ix]*dt;state[ix]=old;prediction=fmaf(old,k[qoff+c],prediction);}
      prediction_partial[part*DN_V+row]=prediction;
      __syncthreads();
      if(part==0u)deltas[row]=(v[voff+row]-(prediction_partial[row]+prediction_partial[DN_V+row]+prediction_partial[2u*DN_V+row]+prediction_partial[3u*DN_V+row]))*bt;
      __syncthreads();
      float result=0.0f,delta=deltas[row];
      for(uint32_t j=0;j<32u;j++){uint32_t c=c0+j;uint64_t ix=sh+(uint64_t)c*DN_V+row;state[ix]+=delta*k[qoff+c];result=fmaf(state[ix],q[qoff+c]*0.08838834764831844f,result);}
      result_partial[part*DN_V+row]=result;
      __syncthreads();
      if(part==0u)out[voff+row]=result_partial[row]+result_partial[DN_V+row]+result_partial[2u*DN_V+row]+result_partial[3u*DN_V+row];
      __syncthreads();
    }else if(part==0u)out[voff+row]=0.0f;
  }
}

