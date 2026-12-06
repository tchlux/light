// Isolated layout experiment; does not change the production engine.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define HIP_OK(x) do { auto e=(x); if(e!=hipSuccess) { std::fprintf(stderr,"%s: %s\n",#x,hipGetErrorString(e));std::exit(1); } } while(0)
template<bool tiled> __global__ void conv(float *out,float *state,
    const float *mixed,const float *kernel,unsigned rows) {
  unsigned channel=tiled ? blockIdx.x*blockDim.x+threadIdx.x : blockIdx.x;
  unsigned row=blockIdx.y;
  if(channel>=10240 || row>=rows || (!tiled && threadIdx.x)) return;
  state+=row*30720;
  float x=mixed[row*10240+channel];
  float y=state[channel*3]*kernel[channel*4]+
          state[channel*3+1]*kernel[channel*4+1]+
          state[channel*3+2]*kernel[channel*4+2]+x*kernel[channel*4+3];
  state[channel*3]=state[channel*3+1];state[channel*3+1]=state[channel*3+2];state[channel*3+2]=x;
  y=y/(1.0f+expf(-y));
  if(channel<2048) out[row*2048+channel]=y;
  else if(channel<4096) out[rows*2048+row*2048+channel-2048]=y;
  else out[rows*4096+row*6144+channel-4096]=y;
}
static void launch(bool tiled,unsigned rows,float *out,float *state,float *mixed,float *weights,hipStream_t stream) {
  if(tiled) hipLaunchKernelGGL(conv<true>,dim3(80,rows),dim3(128),0,stream,out,state,mixed,weights,rows);
  else hipLaunchKernelGGL(conv<false>,dim3(10240,rows),dim3(1),0,stream,out,state,mixed,weights,rows);
  HIP_OK(hipGetLastError());
}
int main() {
  hipStream_t stream;HIP_OK(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
  for(unsigned rows: {1u,4u,8u}) {
    std::vector<float> hstate(rows*30720),hmixed(rows*10240),hweights(40960);
    for(size_t i=0;i<hstate.size();++i)hstate[i]=float(int(i%101)-50)/101;
    for(size_t i=0;i<hmixed.size();++i)hmixed[i]=float(int(i%73)-36)/73;
    for(size_t i=0;i<hweights.size();++i)hweights[i]=float(int(i%41)-20)/41;
    float *states[2],*outputs[2],*mixed,*weights;
    for(unsigned i=0;i<2;++i) {
      HIP_OK(hipMalloc(&states[i],hstate.size()*4));HIP_OK(hipMalloc(&outputs[i],hmixed.size()*4));
      HIP_OK(hipMemcpyAsync(states[i],hstate.data(),hstate.size()*4,hipMemcpyHostToDevice,stream));
    }
    HIP_OK(hipMalloc(&mixed,hmixed.size()*4));HIP_OK(hipMalloc(&weights,hweights.size()*4));
    HIP_OK(hipMemcpyAsync(mixed,hmixed.data(),hmixed.size()*4,hipMemcpyHostToDevice,stream));
    HIP_OK(hipMemcpyAsync(weights,hweights.data(),hweights.size()*4,hipMemcpyHostToDevice,stream));
    // Multi-step state continuation, not only a one-shot output comparison.
    for(unsigned t=0;t<7;++t)for(unsigned i=0;i<2;++i)launch(i,rows,outputs[i],states[i],mixed,weights,stream);
    std::vector<float> reference(hstate.size()),candidate(hstate.size());
    float error=0;
    for(bool state: {false,true}) {
      size_t bytes=(state ? hstate.size() : hmixed.size())*4;
      HIP_OK(hipMemcpyAsync(reference.data(),state?states[0]:outputs[0],bytes,hipMemcpyDeviceToHost,stream));
      HIP_OK(hipMemcpyAsync(candidate.data(),state?states[1]:outputs[1],bytes,hipMemcpyDeviceToHost,stream));
      HIP_OK(hipStreamSynchronize(stream));
      for(size_t j=0;j<bytes/4;++j) {
        if(!std::isfinite(candidate[j]))return 2;
        error=std::max(error,std::abs(reference[j]-candidate[j]));
      }
    }
    if(error!=0) { std::fprintf(stderr,"state/output mismatch: %g\n",error);return 3; }
    hipEvent_t begin,end;HIP_OK(hipEventCreate(&begin));HIP_OK(hipEventCreate(&end));
    std::vector<float> times[2];
    for(unsigned trial=0;trial<12;++trial)for(unsigned order=0;order<2;++order) {
      unsigned i=(order+trial)%2;
      HIP_OK(hipEventRecord(begin,stream));
      for(unsigned repeat=0;repeat<16;++repeat)launch(i,rows,outputs[i],states[i],mixed,weights,stream);
      HIP_OK(hipEventRecord(end,stream));HIP_OK(hipEventSynchronize(end));
      float ms;HIP_OK(hipEventElapsedTime(&ms,begin,end));times[i].push_back(ms/16);
    }
    for(auto &v:times)std::sort(v.begin(),v.end());
    float a=(times[0][5]+times[0][6])/2,b=(times[1][5]+times[1][6])/2;
    std::printf("{\"rows\":%u,\"reference_ms\":%.6f,\"tiled_ms\":%.6f,\"speedup\":%.3f,\"max_error\":%.9g}\n",rows,a,b,a/b,error);
    HIP_OK(hipEventDestroy(begin));HIP_OK(hipEventDestroy(end));
    for(unsigned i=0;i<2;++i){HIP_OK(hipFree(states[i]));HIP_OK(hipFree(outputs[i]));}
    HIP_OK(hipFree(mixed));HIP_OK(hipFree(weights));
  }
  HIP_OK(hipStreamDestroy(stream));
}
