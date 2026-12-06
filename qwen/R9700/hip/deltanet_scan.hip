#include <hip/hip_runtime.h>
#include <stdint.h>
constexpr uint32_t DN_H=48u, DN_K=128u, DN_V=128u;
extern "C" __global__ __launch_bounds__(DN_V)
void light_deltanet_scan_kernel(float *__restrict__ out,const float *__restrict__ q,
 const float *__restrict__ k,const float *__restrict__ v,const float *__restrict__ beta,
 const float *__restrict__ decay,float *__restrict__ state,const uint8_t *__restrict__ initial,
 uint32_t batch,uint32_t tokens,uint32_t valid_tokens) {
  const uint32_t bh=blockIdx.x,b=bh/DN_H,h=bh-b*DN_H,row=threadIdx.x;
  if(b>=batch||row>=DN_V)return;
  const uint64_t sh=((uint64_t)b*DN_H+h)*DN_K*DN_V;
  const uint64_t th=((uint64_t)b*tokens*DN_H+h)*DN_V;
  const uint64_t ss=(uint64_t)b*tokens*DN_H+h;
  if(initial[b]) for(uint32_t c=0;c<DN_K;c++) state[sh+(uint64_t)c*DN_V+row]=0.0f;
  for(uint32_t t=0;t<tokens;t++) {
    const uint64_t off=th+(uint64_t)t*DN_H*DN_V;
    float result=0.0f;
    if(t<valid_tokens) {
      const float bt=beta[ss+(uint64_t)t*DN_H],dt=decay[ss+(uint64_t)t*DN_H];
      const float *kt=k+off,*vt=v+off,*qt=q+off;
      float prediction=0.0f;
      for(uint32_t c=0;c<DN_K;c++) {
        const uint64_t ix=sh+(uint64_t)c*DN_V+row;
        const float old=state[ix]*dt;
        state[ix]=old;
        prediction=fmaf(old,kt[c],prediction);
      }
      const float delta=(vt[row]-prediction)*bt;
      for(uint32_t c=0;c<DN_K;c++) {
        const uint64_t ix=sh+(uint64_t)c*DN_V+row;
        state[ix]=state[ix]+delta*kt[c];
        result=fmaf(state[ix],qt[c],result);
      }
    }
    out[off+row]=result;
  }
}
extern "C" __global__ __launch_bounds__(128,2)
void light_deltanet_scan_grouped_kernel(float *__restrict__ out,const float *__restrict__ q,
 const float *__restrict__ k,const float *__restrict__ v,const float *__restrict__ beta,
 const float *__restrict__ decay,float *__restrict__ state,const uint8_t *__restrict__ initial,
 uint32_t batch,uint32_t tokens,uint32_t valid_tokens, int write_state) {
  __shared__ float prediction_partial[4u*32u];
  __shared__ float result_partial[4u*32u];
  __shared__ float deltas[32u];
  const uint32_t bh=blockIdx.x,b=bh/DN_H,h=bh-b*DN_H,g=h%16u;
  const uint32_t wave=threadIdx.x>>5,lane=threadIdx.x&31u,part=wave&3u,
                 row=blockIdx.y*32u+lane,c0=part*32u;
  if(b>=batch)return;
  const uint64_t sh=((uint64_t)b*DN_H+h)*DN_K*DN_V;
  float cell[32];
  #pragma unroll
  for(uint32_t j=0;j<32u;j++)cell[j]=initial[b]?0.0f:state[sh+(uint64_t)(c0+j)*DN_V+row];
  for(uint32_t t=0;t<tokens;t++){
    const uint64_t voff=((uint64_t)b*tokens+t)*DN_H*DN_V+(uint64_t)h*DN_V;
    if(t<valid_tokens){const uint64_t qoff=((uint64_t)b*tokens+t)*16u*DN_K+(uint64_t)g*DN_K,soff=((uint64_t)b*tokens+t)*DN_H+h;const float bt=beta[soff],dt=decay[soff];float prediction=0.0f;
      #pragma unroll
      for(uint32_t j=0;j<32u;j++){uint32_t c=c0+j;cell[j]*=dt;prediction=fmaf(cell[j],k[qoff+c],prediction);}
      prediction_partial[part*32u+lane]=prediction;
      __syncthreads();
      if(part==0u)deltas[lane]=(v[voff+row]-(prediction_partial[lane]+prediction_partial[32u+lane]+prediction_partial[64u+lane]+prediction_partial[96u+lane]))*bt;
      __syncthreads();
      float result=0.0f,delta=deltas[lane];
      #pragma unroll
      for(uint32_t j=0;j<32u;j++){uint32_t c=c0+j;cell[j]+=delta*k[qoff+c];result=fmaf(cell[j],q[qoff+c]*0.08838834764831844f,result);}
      result_partial[part*32u+lane]=result;
      __syncthreads();
      if(part==0u)out[voff+row]=result_partial[lane]+result_partial[32u+lane]+result_partial[64u+lane]+result_partial[96u+lane];
      __syncthreads();
    }else if(part==0u)out[voff+row]=0.0f;
  }
  if (!write_state) return;
  #pragma unroll
  for(uint32_t j=0;j<32u;j++)state[sh+(uint64_t)(c0+j)*DN_V+row]=cell[j];
}

extern "C" __global__ __launch_bounds__(512,1)
void light_deltanet_scan_grouped_strided_kernel(float *__restrict__ out,
 const float *__restrict__ q,const float *__restrict__ k,
 const float *__restrict__ v,const float *__restrict__ beta,
 const float *__restrict__ decay,float *__restrict__ first_state,
 uint64_t state_stride_floats,uint32_t batch) {
  __shared__ float prediction_partial[4u*DN_V];
  __shared__ float result_partial[4u*DN_V];
  __shared__ float deltas[DN_V];
  const uint32_t bh=blockIdx.x,b=bh/DN_H,h=bh-b*DN_H,g=h%16u;
  const uint32_t wave=threadIdx.x>>5,lane=threadIdx.x&31u,part=wave&3u,
                 row=(wave>>2)*32u+lane,c0=part*32u;
  if(b>=batch)return;
  const uint64_t sh=(uint64_t)b*state_stride_floats+(uint64_t)h*DN_K*DN_V;
  const uint64_t voff=(uint64_t)b*DN_H*DN_V+(uint64_t)h*DN_V;
  const uint64_t qoff=(uint64_t)b*16u*DN_K+(uint64_t)g*DN_K;
  const uint64_t soff=(uint64_t)b*DN_H+h;
  const float bt=beta[soff],dt=decay[soff];float prediction=0.0f;
  for(uint32_t j=0;j<32u;j++){uint32_t c=c0+j;uint64_t ix=sh+(uint64_t)c*DN_V+row;float old=first_state[ix]*dt;first_state[ix]=old;prediction=fmaf(old,k[qoff+c],prediction);}
  prediction_partial[part*DN_V+row]=prediction;
  __syncthreads();
  if(part==0u)deltas[row]=(v[voff+row]-(prediction_partial[row]+prediction_partial[DN_V+row]+prediction_partial[2u*DN_V+row]+prediction_partial[3u*DN_V+row]))*bt;
  __syncthreads();
  float result=0.0f,delta=deltas[row];
  for(uint32_t j=0;j<32u;j++){uint32_t c=c0+j;uint64_t ix=sh+(uint64_t)c*DN_V+row;first_state[ix]+=delta*k[qoff+c];result=fmaf(first_state[ix],q[qoff+c]*0.08838834764831844f,result);}
  result_partial[part*DN_V+row]=result;
  __syncthreads();
  if(part==0u)out[voff+row]=result_partial[row]+result_partial[DN_V+row]+result_partial[2u*DN_V+row]+result_partial[3u*DN_V+row];
}

// A block owns 32 value dimensions of one request/head. Hold the decayed
// state in registers until the rank-one update is ready, so that each state
// element is read and written once. Keep the four original partial sums.
extern "C" __global__ __launch_bounds__(128, 2)
void light_deltanet_step_strided_kernel(float *out, const float *q, const float *k,
    const float *v, const float *beta, const float *decay, float *state,
    uint64_t stride, uint32_t batch) {
  __shared__ float partial[4][32], deltas[32];
  const unsigned sequence = blockIdx.x / DN_H, head = blockIdx.x % DN_H;
  const unsigned lane = threadIdx.x % 32, part = threadIdx.x / 32;
  const unsigned row = blockIdx.y * 32 + lane;
  const unsigned vector = (sequence * 16 + head % 16) * DN_K + part * 32;
  const unsigned value = blockIdx.x * DN_V + row;
  float *cell = state + sequence * stride + head * DN_K * DN_V + part * 32 * DN_V + row;
  const float attenuation = decay[blockIdx.x];
  float saved[32], prediction = 0.0f;
#pragma unroll
  for (unsigned j = 0; j < 32; ++j) {
    saved[j] = cell[j * DN_V] * attenuation;
    prediction = fmaf(saved[j], k[vector + j], prediction);
  }
  partial[part][lane] = prediction;
  __syncthreads();
  if (part == 0)
    deltas[lane] = (v[value] - (partial[0][lane] + partial[1][lane] +
                                 partial[2][lane] + partial[3][lane])) * beta[blockIdx.x];
  __syncthreads();
  const float delta = deltas[lane];
  float result = 0.0f;
#pragma unroll
  for (unsigned j = 0; j < 32; ++j) {
    const float updated = fmaf(delta, k[vector + j], saved[j]);
    cell[j * DN_V] = updated;
    result = fmaf(updated, q[vector + j] * 0.08838834764831844f, result);
  }
  partial[part][lane] = result;
  __syncthreads();
  if (part == 0)
    out[value] = partial[0][lane] + partial[1][lane] + partial[2][lane] + partial[3][lane];
}

extern "C" __global__ __launch_bounds__(128,2)
void light_deltanet_scan_cols_kernel(float *__restrict__ out,const float *__restrict__ q,
 const float *__restrict__ k,const float *__restrict__ v,const float *__restrict__ beta,
 const float *__restrict__ decay,float *__restrict__ state,const uint8_t *__restrict__ initial,
 uint32_t batch,uint32_t tokens,uint32_t valid_tokens) {
  const uint32_t h=blockIdx.x,b=blockIdx.y,wave=threadIdx.y,lane=threadIdx.x;
  constexpr uint32_t CPW=2u;
  const uint32_t col0=(blockIdx.z*4u+wave)*CPW,g=h%16u;
  if(b>=batch||h>=DN_H||col0>=DN_V)return;
  float *sbase=state+((uint64_t)b*DN_H+h)*DN_K*DN_V+(uint64_t)col0*DN_K;
  float st[CPW];
#pragma unroll
  for(uint32_t c=0;c<CPW;c++)st[c]=initial[b]?0.0f:sbase[(uint64_t)c*DN_K+lane];
  for(uint32_t t=0;t<tokens;t++){
    const uint64_t voff=((uint64_t)b*tokens+t)*DN_H*DN_V+(uint64_t)h*DN_V;
    if(t>=valid_tokens){if(lane==0u){
#pragma unroll
      for(uint32_t c=0;c<CPW;c++)out[voff+col0+c]=0.0f;}continue;}
    const uint64_t qoff=((uint64_t)b*tokens+t)*16u*DN_K+(uint64_t)g*DN_K;
    const uint64_t soff=((uint64_t)b*tokens+t)*DN_H+h;
    const float dt=decay[soff],bt=beta[soff],kv=k[qoff+lane],qv=q[qoff+lane]*0.08838834764831844f;
    float sv[CPW],p[CPW],result[CPW];
#pragma unroll
    for(uint32_t c=0;c<CPW;c++){sv[c]=st[c]*dt;p[c]=sv[c]*kv;}
    for(uint32_t step=16u;step;step>>=1u){
#pragma unroll
      for(uint32_t c=0;c<CPW;c++)p[c]+=__shfl_down(p[c],step,32);
    }
#pragma unroll
    for(uint32_t c=0;c<CPW;c++){const float d=(v[voff+col0+c]-__shfl(p[c],0,32))*bt;sv[c]=fmaf(kv,d,sv[c]);st[c]=sv[c];result[c]=sv[c]*qv;}
    for(uint32_t step=16u;step;step>>=1u){
#pragma unroll
      for(uint32_t c=0;c<CPW;c++)result[c]+=__shfl_down(result[c],step,32);
    }
    if(lane==0u){
#pragma unroll
      for(uint32_t c=0;c<CPW;c++)out[voff+col0+c]=result[c];}
  }
#pragma unroll
  for(uint32_t c=0;c<CPW;c++)sbase[(uint64_t)c*DN_K+lane]=st[c];
}
