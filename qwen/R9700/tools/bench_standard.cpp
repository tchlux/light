// Profile the actual target executor at populated KV lengths. HIP launch timing is
// linked only into this executable. The HTTP server retains its normal launch path.
#define NOMINMAX
#include "light_executor.h"
#include <hip/hip_runtime.h>
#include <json.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
constexpr unsigned vocab = 248320;
extern "C" hipError_t bench_read_weights(const void *, unsigned, void *);
extern "C" hipError_t bench_ragged_launch(float *,const float *,const float *,unsigned,unsigned,unsigned,int);
namespace {
void check(hipError_t s) { if (s != hipSuccess) throw std::runtime_error(hipGetErrorString(s)); }
void check(light_status s) { if (s != LIGHT_OK) throw std::runtime_error(light_status_string(s)); }
void emit(const json &line) { std::cout << line.dump() << std::endl; }
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
struct Buffer {
    void *p{};
    explicit Buffer(size_t bytes) { check(hipMalloc(&p, bytes)); }
    ~Buffer() { (void)hipFree(p); }
};
void ragged_screen() {
    constexpr unsigned cap=33792, rows_max=357, width=6144;
    std::vector<uint16_t> host_kv(size_t(cap)*2048);
    std::vector<float> host_q(size_t(rows_max)*width),reference(host_q.size()),actual(host_q.size());
    unsigned seed=77231;
    auto random=[&]{ return seed=1664525u*seed+1013904223u; };
    for(auto &v:host_kv) { unsigned x=random();v=((x>>16)&0x8000)|(0x2800+x%0x1600); }
    for(auto &v:host_q)v=(int(random()>>8)-8388608)/2097152.f;
    Buffer kv(host_kv.size()*2),q(host_q.size()*4),out(host_q.size()*4);
    check(hipMemcpy(kv.p,host_kv.data(),host_kv.size()*2,hipMemcpyHostToDevice));
    check(hipMemcpy(q.p,host_q.data(),host_q.size()*4,hipMemcpyHostToDevice));
    for(unsigned ctx:{2048u,8192u,32768u}) for(unsigned rows:{16u,32u,64u,96u,133u,192u,261u,357u}) {
        for(int mode:{0,1,24,32,34,38,62,64}) {
            auto launch=[&]{check(bench_ragged_launch((float*)out.p,(const float*)q.p,
                                      (const float*)kv.p,rows,ctx,cap,mode));};
            launch();check(hipMemcpy(actual.data(),out.p,size_t(rows)*width*4,hipMemcpyDeviceToHost));
            if(!mode)reference=actual;
            auto begin=Clock::now();
            for(int i=0;i<3;++i)launch();
            check(hipDeviceSynchronize());
            emit({{"base",ctx},{"rows",rows},{"mode",mode},{"ms",elapsed(begin)/3},
                  {"exact",!std::memcmp(actual.data(),reference.data(),size_t(rows)*width*4)}});
        }
    }
}
struct Span {
    const void *fn;
    dim3 grid, block;
    const light_gguf_tensor *tensor;
    double fence_ms;
    float device_ms;
};
struct Events { hipEvent_t begin{},end{}; };
std::vector<Events> pending;
bool queued_events=false;
hipEvent_t begin_event{}, end_event{};
std::vector<Span> spans;
std::unordered_map<const void *, const light_gguf_tensor *> weights;
std::unordered_map<const void *, std::string> names;
bool capture = false;
auto key(const Span &s) {
    return std::make_tuple(names.at(s.fn), s.grid.x, s.grid.y, s.grid.z, s.block.x, s.block.y,
                           s.block.z, s.tensor ? s.tensor->role : LIGHT_GGUF_ROLE_UNKNOWN,
                           s.tensor ? s.tensor->ggml_type : ~0u,
                           s.tensor ? s.tensor->dims[0] : 0, s.tensor ? s.tensor->dims[1] : 0);
}
void start_capture() {
    spans.clear();
    capture = true;
}
void finish_capture(const char *phase, unsigned lanes, unsigned context, unsigned inputs) {
    capture = false;
    check(hipDeviceSynchronize());
    struct Stats { Span span{}; unsigned count{}; double ms{}, fence_ms{}; unsigned invalid{}; uint64_t bytes{}; std::vector<float> valid_ms; };
    std::map<decltype(key(Span{})), Stats> groups;
    for (size_t i = 0; i < spans.size(); ++i) {
        auto &g = groups[key(spans[i])];
        float ms=spans[i].device_ms;
        if (queued_events) check(hipEventElapsedTime(&ms,pending[i].begin,pending[i].end));
        // ROCm on Windows occasionally returns a negative sub-microsecond
        // duration. Keep its host bracket and report it as a missing GPU span.
        const bool valid=ms>=0 && std::isfinite(ms);
        if (!valid) ++g.invalid;
        g.span = spans[i];
        g.count++;
        if (valid) { g.ms += ms; g.valid_ms.push_back(ms); }
        g.fence_ms += spans[i].fence_ms;
        if (g.span.tensor) g.bytes += g.span.tensor->byte_size;
    }
    json kernels = json::array();
    for (auto &[k, g] : groups) {
        const auto &s = g.span;
        json row{{"kernel", names.at(s.fn)}, {"grid",{s.grid.x,s.grid.y,s.grid.z}},
                 {"block",{s.block.x,s.block.y,s.block.z}}, {"calls",g.count}, {"ms",g.ms},{"invalid_gpu_events",g.invalid},{"fence_ms",g.fence_ms}};
        if (!g.valid_ms.empty()) {
            std::sort(g.valid_ms.begin(),g.valid_ms.end());
            size_t n=g.valid_ms.size();
            row["median_ms"]=(g.valid_ms[(n-1)/2]+g.valid_ms[n/2])*.5;
            row["max_ms"]=g.valid_ms.back();
        }
        if (s.tensor) row.update(json{{"role",light_gguf_role_string(s.tensor->role)},
            {"type",s.tensor->ggml_type},{"K",s.tensor->dims[0]},{"N",s.tensor->dims[1]},
            {"matrix_bytes",g.bytes}});
        kernels.push_back(std::move(row));
    }
    if (spans.empty()) throw std::runtime_error("empty kernel profile");
    emit({{"kind","profile"},{"phase",phase},{"lanes",lanes},{"context",context},
          {"inputs",inputs},{"timing",queued_events?"queued_events":"fenced_events"},{"calls",spans.size()},{"kernels",kernels}});
}
uint64_t digest(const float *p, size_t n) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i=0; i<n; ++i) {
        if (!std::isfinite(p[i])) throw std::runtime_error("nonfinite logit");
        uint32_t bits;
        std::memcpy(&bits, p+i, sizeof(bits));
        h = (h ^ bits) * 1099511628211ull;
    }
    return h;
}
void bandwidth(const light_native_model &m) {
    constexpr unsigned bytes = 512u << 20;
    Buffer out(1024u*256*16);
    for (unsigned run=0; run<6; ++run) {
        auto begin = Clock::now();
        for (unsigned pass=0; pass<32; ++pass)
            check(bench_read_weights((const char *)m.device_weights + (pass%16)*uint64_t(bytes),
                                     bytes/16, out.p));
        check(hipDeviceSynchronize());
        double ms = elapsed(begin);
        emit({{"kind","read_bandwidth"},{"trial",run},{"read_bytes",uint64_t(bytes)*32},
              {"ms",ms},{"GB_s",uint64_t(bytes)*32/(ms*1e6)}});
    }
    // Alternate a 16-byte read and half a GiB. A trace must charge the long
    // read to its own grid. Detect driver/timestamp attribution mistakes here.
    start_capture();
    for (unsigned i=0; i<8; ++i) {
        check(bench_read_weights(m.device_weights,1,out.p));
        check(bench_read_weights((const char *)m.device_weights+uint64_t(i)*bytes,bytes/16,out.p));
    }
    finish_capture("calibrate",1,0,8);
}
void run_case(light_native_model &m, const std::vector<unsigned> &prompt, unsigned ctx,
              unsigned max_lanes, unsigned steps, bool profile) {
    const unsigned capacity = (ctx + steps + 512u + 255u) & ~255u;
    light_executor one{};
    check(light_executor_bind(&one,&m,1));
    light_executor_sequence first{1,0,capacity,0,0,1,0};
    check(light_executor_bind_sequences(&one,&first,1));
    check(light_executor_clear_sequence_state(&one,&first));
    std::vector<float> logits(vocab*max_lanes);
    auto begin = Clock::now();
    check(light_executor_forward(&one,prompt.data(),ctx,logits.data(),vocab));
    check(hipDeviceSynchronize());
    const double prefill_ms = elapsed(begin);
    emit({{"kind","prefill"},{"context",ctx},{"ms",prefill_ms},{"logits_hash",digest(logits.data(),vocab)}});
    Buffer saved_state(LIGHT_RUNTIME_DELTA_STATE_ROW_BYTES);
    auto *state = (char *)m.runtime.plan.region[LIGHT_RUNTIME_REGION_RECURRENT].address;
    auto *kv = (char *)m.runtime.plan.region[LIGHT_RUNTIME_REGION_Q8_KV].address;
    check(hipMemcpy(saved_state.p,state,LIGHT_RUNTIME_DELTA_STATE_ROW_BYTES,hipMemcpyDeviceToDevice));
    if (profile) {
        // At the same context, capture an actual subsequent 512-row prefill chunk.
        // At the short point capture a standalone tail as well.
        start_capture();
        check(light_executor_forward(&one,prompt.data(),512,logits.data(),vocab));
        finish_capture("prefill",1,ctx,512);
        if (ctx >= 2048) {
            first.context_tokens = first.position = ctx;
            check(hipMemcpy(state,saved_state.p,LIGHT_RUNTIME_DELTA_STATE_ROW_BYTES,hipMemcpyDeviceToDevice));
            check(light_executor_bind_sequences(&one,&first,1));
            start_capture();
            check(light_executor_forward(&one,prompt.data(),133,logits.data(),vocab));
            finish_capture("tail",1,ctx,133);
            first.context_tokens = first.position = 0;
        }
        if (ctx == 128) {
            check(light_executor_bind_sequences(&one,&first,1));
            check(light_executor_clear_sequence_state(&one,&first));
            start_capture();
            check(light_executor_forward(&one,prompt.data(),ctx,logits.data(),vocab));
            finish_capture("prefill",1,0,ctx);
        }
    }
    for (unsigned lanes=1; lanes<=max_lanes; lanes*=2) {
        light_executor e{};
        check(light_executor_bind(&e,&m,lanes));
        std::vector<light_executor_sequence> seq(lanes);
        for (unsigned i=0; i<lanes; ++i) {
            seq[i] = {i+1ull,i*capacity,capacity,ctx,i,1,ctx};
            check(hipMemcpy(state+uint64_t(i)*LIGHT_RUNTIME_DELTA_STATE_ROW_BYTES,saved_state.p,
                            LIGHT_RUNTIME_DELTA_STATE_ROW_BYTES,hipMemcpyDeviceToDevice));
            uint64_t bytes=uint64_t(capacity)*LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN;
            if (i) check(hipMemcpy(kv+i*bytes,kv,bytes,hipMemcpyDeviceToDevice));
        }
        check(light_executor_bind_sequences(&e,seq.data(),lanes));
        std::vector<unsigned> tokens(lanes);
        std::vector<uint64_t> hashes;
        auto step = [&](unsigned t) {
            for (unsigned i=0; i<lanes; ++i) tokens[i]=prompt[(t*19+i*521)%prompt.size()];
            check(light_executor_forward_batch(&e,tokens.data(),1,logits.data(),uint64_t(lanes)*vocab));
        };
        step(0);
        for (unsigned trial=0; trial<3; ++trial) {
            begin=Clock::now();
            for (unsigned t=0; t<steps; ++t) step(1+t+trial*steps);
            check(hipDeviceSynchronize());
            const double ms=elapsed(begin);
            hashes.push_back(digest(logits.data(),size_t(lanes)*vocab));
            emit({{"kind","decode"},{"context",ctx},{"lanes",lanes},{"trial",trial},
                  {"steps",steps},{"ms",ms},{"tps",1000*lanes*steps/ms},{"logits_hash",hashes.back()}});
        }
        if (profile) {
            start_capture();
            for (unsigned t=0;t<3;++t) step(1+3*steps+t);
            finish_capture("decode",lanes,ctx+1+3*steps,3);
        }
    }
}
}

// The benchmark alone interposes both HIP launch syntaxes. Untraced passes
// supply the throughput numbers. Serialized passes attribute each kernel.
extern "C" hipError_t hipLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args,
                                      size_t shared, hipStream_t stream) {
    if (!capture) return hipExtLaunchKernel(fn,grid,block,args,shared,stream,nullptr,nullptr,0);
    auto it=names.find(fn);
    if (it==names.end()) {
        hipFunction_t function{};
        check(hipGetFuncBySymbol(&function,fn));
        const char *name=hipKernelNameRef(function);
        it=names.emplace(fn,name ? name : "(unknown)").first;
    }
    const std::string &name=it->second;
    const light_gguf_tensor *tensor=nullptr;
    int w=-1;
    if (name.find("mul_mat_q")!=std::string::npos && name.find("fixup")==std::string::npos) w=0;
    if (name.find("matvec")!=std::string::npos || name.find("light_mmq_q8_small")!=std::string::npos ||
        name.find("light_quant_m512")!=std::string::npos || name.find("light_quant_gather")!=std::string::npos) w=2;
    if (w>=0) {
        const void *p; std::memcpy(&p,args[w],sizeof(p));
        auto found=weights.find(p);
        if(found!=weights.end()) tensor=found->second;
    }
    if (queued_events) {
        // Queue ordinary HIP marker events around each dispatch. Record the
        // stop marker after the launch; harvest timings only after the phase.
        const size_t index=spans.size();
        if (index==pending.size()) {
            Events next{};
            check(hipEventCreate(&next.begin)); check(hipEventCreate(&next.end));
            pending.push_back(next);
        }
        check(hipEventRecord(pending[index].begin,stream));
        auto status=hipExtLaunchKernel(fn,grid,block,args,shared,stream,nullptr,nullptr,0);
        if (status!=hipSuccess) return status;
        check(hipEventRecord(pending[index].end,stream));
        spans.push_back({fn,grid,block,tensor,0,0});
        return hipSuccess;
    }
    // Windows HIP's extended-launch timestamps can associate a long dispatch
    // with the previous launch. Fence each bracket and capture both clocks.
    check(hipStreamSynchronize(stream));
    check(hipEventRecord(begin_event,stream));
    const auto start=Clock::now();
    auto result=hipExtLaunchKernel(fn,grid,block,args,shared,stream,nullptr,nullptr,0);
    if (result!=hipSuccess) return result;
    check(hipEventRecord(end_event,stream));
    check(hipEventSynchronize(end_event));
    const double fence_ms=elapsed(start);
    float device_ms;
    check(hipEventElapsedTime(&device_ms,begin_event,end_event));
    spans.push_back({fn,grid,block,tensor,fence_ms,device_ms});
    return hipSuccess;
}

int main(int argc,char **argv) {
    try {
        if (argc==2 && std::string(argv[1])=="ragged") { ragged_screen(); return 0; }
        if (argc<6) throw std::runtime_error("bench_standard MODEL TOKENS.json STEPS TRACE(0=off/1=fenced/2=queued) CONTEXT [...]");
        std::ifstream file(argv[2]);
        const auto prompt=json::parse(file).get<std::vector<unsigned>>();
        unsigned steps=std::stoul(argv[3]);
        if (!steps || steps>128) throw std::runtime_error("steps must be 1..128");
        std::vector<std::pair<unsigned,unsigned>> cases;
        unsigned pool=0;
        for (int i=5;i<argc;++i) {
            unsigned ctx=std::stoul(argv[i]), lanes=ctx>=32768 ? 2 : 8;
            if (!ctx || ctx>prompt.size() || prompt.size()<512) throw std::runtime_error("invalid context");
            const unsigned capacity=(ctx+steps+512u+255u)&~255u;
            pool=std::max(pool,capacity*lanes);
            cases.emplace_back(ctx,lanes);
        }
        light_native_model m{};
        check(light_native_model_load_with_kv_capacity(&m,argv[1],pool));
        for (unsigned i=0;i<m.inventory.tensor_count;++i)
            weights.emplace(light_native_tensor_device(&m,i),&m.inventory.tensors[i]);
        queued_events=std::atoi(argv[4])==2;
        if (std::atoi(argv[4])) {
            check(hipEventCreate(&begin_event)); check(hipEventCreate(&end_event));
            bandwidth(m);
        }
        for (auto [ctx,lanes]:cases) run_case(m,prompt,ctx,lanes,steps,std::atoi(argv[4])!=0);
        for (auto p:pending) { check(hipEventDestroy(p.begin)); check(hipEventDestroy(p.end)); }
        if (begin_event) { check(hipEventDestroy(begin_event)); check(hipEventDestroy(end_event)); }
        light_native_model_free(&m);
    } catch (const std::exception &e) { std::cerr<<e.what()<<std::endl; return 1; }
}
