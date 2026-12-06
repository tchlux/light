#include "light_model_ops.h"
#include "light_llama_mmq.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

extern "C" __global__ void light_attention_native_tile_kernel(float *, const float *,
    const float *, uint32_t, uint32_t, uint32_t);
extern "C" __global__ void light_attention_parallel_tile_kernel(float *, const float *,
    const float *, uint32_t, uint32_t, uint32_t, const void *, uint32_t, uint32_t);
namespace {
void ok(bool value) { if (!value) throw std::runtime_error("GPU regression"); }
void hip(hipError_t s) { if (s!=hipSuccess) throw std::runtime_error(hipGetErrorString(s)); }
struct Buffer {
    void *p; explicit Buffer(size_t n) { hip(hipMalloc(&p,n)); }
    ~Buffer() { (void)hipFree(p); }
    float *f() { return (float *)p; }
};
void test_decode_projection() {
    auto *ctx = light_mmq_context_create();
    ok(ctx != nullptr);
    constexpr unsigned columns = 192, rows = 8;
    std::mt19937 rng(5673);
    for (auto [type, block_bytes] : {std::pair{LIGHT_MMQ_Q4_K,144}, {LIGHT_MMQ_Q5_K,176},
                                    {LIGHT_MMQ_Q6_K,210}, {LIGHT_MMQ_IQ4_XS,136}})
    for (unsigned k : {256u, 5120u, 17408u}) {
        const int stride = k / 256 * block_bytes;
        std::vector<unsigned char> weights(columns * stride);
        // Vary all fields, while keeping all embedded FP16 scales finite.
        for (auto &byte : weights) byte = rng() & 0x3f;
        std::vector<float> input(k * rows), products(columns * 2 * rows), fused(columns * rows + 1);
        for (auto &x : input) x = std::uniform_real_distribution<float>(-7, 5)(rng);
        Buffer w(weights.size()), x(input.size()*4), packed(light_mmq_q8_1_bytes(k, 2*rows)),
               p(products.size()*4), out(fused.size()*4);
        hip(hipMemcpy(w.p, weights.data(), weights.size(), hipMemcpyHostToDevice));
        hip(hipMemcpy(x.p, input.data(), input.size()*4, hipMemcpyHostToDevice));
        hip(hipMemset(out.p, 0x44, fused.size()*4));
        const light_mmq_matrix matrix{w.p, k, columns, stride};
        ok(!light_mmq_pack_compensated(type, x.f(), packed.p, k, rows, nullptr));
        ok(!light_mmq_launch_packed(ctx, type, &matrix, packed.p, p.f(), 2*rows, nullptr));
        ok(!light_add_f32(p.f(), p.f(), p.f() + columns*rows, columns*rows, nullptr));
        ok(!light_mmq_compensated_eight(type, &matrix, packed.p, out.f(), nullptr));
        hip(hipMemcpy(products.data(), p.p, products.size()*4, hipMemcpyDeviceToHost));
        hip(hipMemcpy(fused.data(), out.p, fused.size()*4, hipMemcpyDeviceToHost));
        ok(!std::memcmp(products.data(), fused.data(), columns*rows*4));
        const uint32_t guard = 0x44444444;
        ok(!std::memcmp(&fused.back(), &guard, sizeof(guard)));
    }
    light_mmq_context_destroy(ctx);
    std::puts("12 eight-lane projections matched separate MMQ and FP32 addition");
}
void test_pack() {
    std::mt19937 rng(9371);
    for (auto type:{LIGHT_MMQ_Q4_K,LIGHT_MMQ_Q5_K,LIGHT_MMQ_Q6_K,LIGHT_MMQ_IQ4_XS})
    for (unsigned rows:{4u,8u}) for(unsigned k:{5120u,6144u,17408u}) {
        size_t bytes=light_mmq_q8_1_bytes(k,rows);
        Buffer in(k*rows*4), residual(k*rows*4), a(bytes), b(bytes), ref(2*bytes), out(2*bytes);
        std::vector<float> x(k*rows);
        for (auto &v:x) v=std::uniform_real_distribution<float>(-19,17)(rng);
        std::fill_n(x.begin(),128,0);
        hip(hipMemcpy(in.p,x.data(),x.size()*4,hipMemcpyHostToDevice));
        bool ds=type==LIGHT_MMQ_Q4_K || type==LIGHT_MMQ_Q5_K;
        ok(!light_mmq_pack_q8_1(type,in.f(),a.p,k,rows,nullptr));
        ok((ds ? light_q8_residual_f32 : light_q8_d4_residual_f32)(residual.f(),in.f(),a.p,rows,k,nullptr)==LIGHT_OK);
        ok(!light_mmq_pack_q8_1(type,residual.f(),b.p,k,rows,nullptr));
        if (ds) ok(light_q8_sum_correction(b.p,in.f(),a.p,rows,k,nullptr)==LIGHT_OK);
        ok(light_q8_interleave_rows(ref.p,a.p,b.p,rows,k,nullptr)==LIGHT_OK);
        ok(!light_mmq_pack_compensated(type,in.f(),out.p,k,rows,nullptr));
        std::vector<unsigned char> before(2*bytes), after(before.size());
        hip(hipMemcpy(before.data(),ref.p,before.size(),hipMemcpyDeviceToHost));
        hip(hipMemcpy(after.data(),out.p,after.size(),hipMemcpyDeviceToHost));
        ok(before==after);
    }
    std::puts("48 compensated packs matched byte for byte");
}
void test_tiles() {
    std::mt19937 rng(2816);
    constexpr unsigned capacity=8448;
    std::vector<uint16_t> cache(8ull*capacity*256);
    for(auto &v:cache) v=(rng()&0x8000u) | (0x2800+rng()%0x1800u);
    std::vector<float> query(6144);
    for(auto &v:query) v=std::uniform_real_distribution<float>(-3,3)(rng);
    Buffer kv(cache.size()*2),q(query.size()*4);
    hip(hipMemcpy(kv.p,cache.data(),cache.size()*2,hipMemcpyHostToDevice));
    hip(hipMemcpy(q.p,query.data(),query.size()*4,hipMemcpyHostToDevice));
    for (unsigned ctx:{31u,255u,256u,257u,1024u,8193u}) {
        const unsigned tiles=(ctx+255)/256, count=tiles*24*32*10;
        Buffer baseline(count*4), candidate(count*4);
        light_attention_native_tile_kernel<<<8*tiles,32>>>(baseline.f(),q.f(),kv.f(),ctx,tiles,capacity);
        light_attention_parallel_tile_kernel<<<24*tiles,128>>>(candidate.f(),q.f(),kv.f(),capacity,ctx,tiles,nullptr,1,0);
        std::vector<float> a(count),b(count);
        hip(hipMemcpy(a.data(),baseline.p,count*4,hipMemcpyDeviceToHost));
        hip(hipMemcpy(b.data(),candidate.p,count*4,hipMemcpyDeviceToHost));
        unsigned bad[10]{};
        for(unsigned j=0;j<count;++j) if(std::memcmp(&a[j],&b[j],4)) ++bad[j%10];
        if (std::memcmp(a.data(),b.data(),count*4)) {
            std::printf("context %u mismatches by partial field:",ctx);
            for(auto n:bad) std::printf(" %u",n);
            std::puts("");
            throw std::runtime_error("attention partials");
        }
    }
    std::puts("all 256-key partial maxima, denominators and values matched");
}
}
int main() {
    try { test_pack(); test_tiles(); test_decode_projection(); }
    catch (const std::exception &e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
}
