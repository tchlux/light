#include "light_deltanet.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

extern "C" __global__ void reference_delta_grouped(float *,const float *,const float *,const float *,
    const float *,const float *,float *,const uint8_t *,uint32_t,uint32_t,uint32_t);
namespace {
void hip(hipError_t e) { if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
struct memory {
  void *p;
  explicit memory(size_t n) { hip(hipMalloc(&p,n)); }
  ~memory() { (void)hipFree(p); }
  float *f() { return (float *)p; }
};
void upload(memory &d, const std::vector<float> &v) {
  hip(hipMemcpy(d.p,v.data(),v.size()*4,hipMemcpyHostToDevice));
}
void equal(memory &a, memory &b, size_t size, const char *label) {
  std::vector<float> x(size),y(size);
  hip(hipMemcpy(x.data(),a.p,size*4,hipMemcpyDeviceToHost));
  hip(hipMemcpy(y.data(),b.p,size*4,hipMemcpyDeviceToHost));
  if (std::memcmp(x.data(),y.data(),size*4)) throw std::runtime_error(label);
}
float random(uint32_t &s) { s=s*1664525u+1013904223u; return ((s>>8)/8388608.0f-1.0f); }
void run(unsigned batch, unsigned rows, unsigned valid, bool clear) {
  constexpr unsigned guard=16;
  const size_t nq=(size_t)batch*rows*16*128, nv=(size_t)batch*rows*48*128;
  const size_t nc=(size_t)batch*rows*48, ns=(size_t)batch*48*128*128;
  std::vector<float> q(nq),k(nq),v(nv),beta(nc),decay(nc),state(ns+2*guard),output(nv+2*guard,1234.5f);
  uint32_t seed=5727;
  for (auto &x:q)x=random(seed)*.1f;
  for (auto &x:k)x=random(seed)*.1f;
  for (auto &x:v)x=random(seed);
  for (auto &x:beta)x=.5f+.4f*random(seed);
  for (auto &x:decay)x=.9f+.09f*random(seed);
  for (auto &x:state)x=random(seed)*.01f;
  std::vector<uint8_t> initial(batch);
  for (unsigned b=0;b<batch;++b)initial[b]=clear ? (b%2==0) : 0;
  memory dq(nq*4),dk(nq*4),dv(nv*4),db(nc*4),dd(nc*4),di(batch);
  memory so(state.size()*4),sn(state.size()*4),oo(output.size()*4),on(output.size()*4);
  upload(dq,q);upload(dk,k);upload(dv,v);upload(db,beta);upload(dd,decay);
  upload(so,state);upload(sn,state);upload(oo,output);upload(on,output);
  hip(hipMemcpy(di.p,initial.data(),batch,hipMemcpyHostToDevice));
  auto reference=[&] {
    reference_delta_grouped<<<batch*48,512>>>(oo.f()+guard,dq.f(),dk.f(),dv.f(),db.f(),dd.f(),
        so.f()+guard,(const uint8_t *)di.p,batch,rows,valid);
    hip(hipGetLastError());
  };
  auto candidate=[&] {
    if (light_deltanet_scan_grouped(on.f()+guard,dq.f(),dk.f(),dv.f(),db.f(),dd.f(),
        sn.f()+guard,(const uint8_t *)di.p,batch,rows,valid,nullptr)!=LIGHT_OK)
      throw std::runtime_error("candidate launch");
  };
  reference();candidate();hip(hipDeviceSynchronize());
  equal(oo,on,output.size(),"output mismatch or guard overwrite");
  equal(so,sn,state.size(),"state mismatch or guard overwrite");
  if (batch!=1 || valid!=rows || !clear) return;
  hipEvent_t start,stop;hip(hipEventCreate(&start));hip(hipEventCreate(&stop));
  float ms[2]{};
  for (int variant=0;variant<2;++variant) {
    hip(hipEventRecord(start));
    for (int repeat=0;repeat<10;++repeat) {if(variant)candidate();else reference();}
    hip(hipEventRecord(stop));hip(hipEventSynchronize(stop));
    hip(hipEventElapsedTime(&ms[variant],start,stop));
  }
  hip(hipEventDestroy(start));hip(hipEventDestroy(stop));
  std::printf("rows=%u baseline_ms=%.6f candidate_ms=%.6f speedup=%.3f\n",rows,ms[0]/10,ms[1]/10,ms[0]/ms[1]);
}
}
int main() {
  try {
    unsigned count=0;
    for(unsigned batch:{1u,2u,8u})for(unsigned rows:{1u,16u,64u,512u})
      for(unsigned valid:{0u,rows-1,rows})for(bool clear:{false,true}) {
        run(batch,rows,valid,clear);++count;
      }
    std::printf("delta_register=pass cases=%u output_and_state_bit_exact_with_guards\n",count);
    return 0;
  } catch(const std::exception &e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
}
