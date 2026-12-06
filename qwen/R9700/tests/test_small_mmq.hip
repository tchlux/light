#include "light_llama_mmq.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
void hip(hipError_t e) { if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e)); }
void require(bool b) {if(!b)throw std::runtime_error("small MMQ mismatch");}
struct memory {
  void *p;
  explicit memory(size_t size) {hip(hipMalloc(&p,size));}
  ~memory(){(void)hipFree(p);}
};
void disable(const char *value) {
#ifdef _WIN32
  _putenv_s("LIGHT_DISABLE_SMALL_MMQ",value);
#else
  setenv("LIGHT_DISABLE_SMALL_MMQ",value,1);
#endif
}
uint32_t next(uint32_t &s) {return s=s*1664525u+1013904223u;}
}
int main() {
  try {
    disable("1");auto *reference=light_mmq_context_create();
    disable("0");auto *candidate=light_mmq_context_create();
    require(reference && candidate);
    constexpr unsigned k=5120,guard=16;
    unsigned cases=0;
    for(unsigned m:{1u,47u,48u,64u})for(unsigned rows:{1u,2u,3u,8u,16u,32u,63u,64u}) {
      std::vector<unsigned char> weights(m*(k/32)*34);
      std::vector<float> input(rows*k),a(rows*m+2*guard,1234.5f),b(a);
      uint32_t rng=157;
      for(unsigned block=0;block<m*(k/32);++block) {
        const uint16_t scale=(uint16_t)(0x1800u+next(rng)%4096u);
        std::memcpy(weights.data()+block*34,&scale,2);
        for(unsigned j=0;j<32;++j)weights[block*34+2+j]=(unsigned char)(next(rng)>>24);
      }
      for(auto &x:input)x=((next(rng)>>8)/8388608.0f-1.0f)*3;
      memory w(weights.size()),x(input.size()*4),packed(light_mmq_q8_1_bytes(k,rows));
      memory oa(a.size()*4),ob(a.size()*4);
      hip(hipMemcpy(w.p,weights.data(),weights.size(),hipMemcpyHostToDevice));
      hip(hipMemcpy(x.p,input.data(),input.size()*4,hipMemcpyHostToDevice));
      hip(hipMemcpy(oa.p,a.data(),a.size()*4,hipMemcpyHostToDevice));
      hip(hipMemcpy(ob.p,b.data(),b.size()*4,hipMemcpyHostToDevice));
      require(!light_mmq_pack_q8_1(LIGHT_MMQ_Q8_0,(float *)x.p,packed.p,k,rows,nullptr));
      light_mmq_matrix matrix{w.p,k,m,k/32*34};
      auto launch=[&](bool optimized) {
        require(!light_mmq_launch_packed(optimized?candidate:reference,LIGHT_MMQ_Q8_0,&matrix,packed.p,
            (float *)(optimized?ob.p:oa.p)+guard,rows,nullptr));
      };
      launch(false);launch(true);hip(hipDeviceSynchronize());
      hip(hipMemcpy(a.data(),oa.p,a.size()*4,hipMemcpyDeviceToHost));
      hip(hipMemcpy(b.data(),ob.p,b.size()*4,hipMemcpyDeviceToHost));
      require(!std::memcmp(a.data(),b.data(),a.size()*4));++cases;
      if(m!=48 || (rows!=16 && rows!=64))continue;
      hipEvent_t begin,end;hip(hipEventCreate(&begin));hip(hipEventCreate(&end));
      float ms[2];
      for(int variant=0;variant<2;++variant) {
        for(int i=0;i<20;++i)launch(variant);
        hip(hipEventRecord(begin));
        for(int i=0;i<100;++i)launch(variant);
        hip(hipEventRecord(end));hip(hipEventSynchronize(end));
        hip(hipEventElapsedTime(&ms[variant],begin,end));
      }
      std::printf("rows=%u reference_ms=%.6f candidate_ms=%.6f speedup=%.3f\n",rows,ms[0]/100,ms[1]/100,ms[0]/ms[1]);
      hip(hipEventDestroy(begin));hip(hipEventDestroy(end));
    }
    light_mmq_context_destroy(reference);light_mmq_context_destroy(candidate);
    std::printf("small_mmq=pass cases=%u bit_exact_with_guards\n",cases);
    return 0;
  } catch(const std::exception &e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
}
