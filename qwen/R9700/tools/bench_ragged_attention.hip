#include <hip/hip_runtime.h>

extern "C" __global__ void light_q8_attention_native_kernel(float *,const float *,const float *,
    uint32_t,uint32_t,uint32_t);
extern "C" __global__ void light_q8_attention_short_kernel(float *,const float *,const float *,
    uint32_t,uint32_t,uint32_t);

// Search the shape of an ordered wave implementation for irregular prefill.
template<unsigned heads, unsigned waves>
__global__ __launch_bounds__(32*waves) static void ragged_heads(float *out,const float *q,
    const uint16_t *kv,unsigned rows,unsigned base,unsigned capacity) {
    unsigned job=blockIdx.x*waves+threadIdx.x/32, row=job/(24/heads), head=job%(24/heads)*heads;
    if (row>=rows) return;
    unsigned lane=threadIdx.x%32;
    unsigned long long qi=((unsigned long long)row*24+head)*256+lane;
    const uint16_t *keys=kv+(unsigned long long)(head/6)*capacity*256+lane;
    const uint16_t *values=keys+(unsigned long long)4*capacity*256;
    float query[heads][8], acc[heads][8]={}, mx[heads],den[heads]={};
#pragma unroll
    for(unsigned h=0;h<heads;++h) {
        mx[h]=-3.402823466e38f;
#pragma unroll
        for(unsigned j=0;j<8;++j)query[h][j]=q[qi+h*256+j*32];
    }
    for(unsigned pos=0;pos<base+row+1;++pos) {
        float dot[heads]={}, value[8];
#pragma unroll
        for(unsigned j=0;j<8;++j) {
            const float key=(float)__builtin_bit_cast(_Float16,keys[pos*256+j*32]);
            value[j]=(float)__builtin_bit_cast(_Float16,values[pos*256+j*32]);
#pragma unroll
            for(unsigned h=0;h<heads;++h)dot[h]=fmaf(query[h][j],key,dot[h]);
        }
#pragma unroll
        for(unsigned h=0;h<heads;++h) {
#pragma unroll
            for(unsigned d=16;d;d>>=1)dot[h]+=__shfl_down(dot[h],d,32);
            const float score=__shfl(dot[h],0,32)*0.0625f;
            const float next=fmaxf(mx[h],score), weight=expf(score-next);
            if(next==mx[h]) {
                den[h]+=weight;
#pragma unroll
                for(unsigned j=0;j<8;++j)acc[h][j]=fmaf(value[j],weight,acc[h][j]);
            } else {
                const float scale=expf(mx[h]-next);
                den[h]=fmaf(den[h],scale,weight);
#pragma unroll
                for(unsigned j=0;j<8;++j)acc[h][j]=fmaf(value[j],weight,__fmul_rn(acc[h][j],scale));
                mx[h]=next;
            }
        }
    }
#pragma unroll
    for(unsigned h=0;h<heads;++h)
#pragma unroll
        for(unsigned j=0;j<8;++j)out[qi+h*256+j*32]=acc[h][j]/den[h];
}
extern "C" hipError_t bench_ragged_launch(float *out,const float *q,const float *kv,
        unsigned rows,unsigned base,unsigned cap,int mode) {
#define LAUNCH_HEADS(h,w) ragged_heads<h,w><<<(rows*(24/h)+w-1)/w,32*w>>>(out,q,(const uint16_t *)kv,rows,base,cap)
    switch(mode) {
        case 0: light_q8_attention_native_kernel<<<rows*24,32>>>(out,q,kv,rows,base,cap); break;
        case 1: light_q8_attention_short_kernel<<<rows*24,128>>>(out,q,kv,rows,base,cap); break;
        case 14: LAUNCH_HEADS(1,4);break;
        case 18: LAUNCH_HEADS(1,8);break;
        case 24: LAUNCH_HEADS(2,4);break;
        case 32: LAUNCH_HEADS(3,2);break;
        case 34: LAUNCH_HEADS(3,4);break;
        case 38: LAUNCH_HEADS(3,8);break;
        case 62: LAUNCH_HEADS(6,2);break;
        case 64: LAUNCH_HEADS(6,4);break;
        default: return hipErrorInvalidValue;
    }
#undef LAUNCH_HEADS
    return hipGetLastError();
}
