#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "light_native.h"
#include "light_llama_mmq.h"
#include "light_quant.h"
#include "light_q8_1_ds4.h"
#include <hip/hip_runtime.h>
#include <json.hpp>
#include <algorithm>
#include <iostream>
#include <map>
#include <cstring>
#include <memory>
#include <chrono>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace {
void hip(hipError_t code) {
  if (code != hipSuccess) throw std::runtime_error(hipGetErrorString(code));
}
struct buffer {
  void *p = nullptr;
  explicit buffer(size_t n) { hip(hipMalloc(&p, n)); }
  ~buffer() { (void)hipFree(p); }
};
struct model {
  light_native_model value{};
  model(const char *path) {
    light_native_model_init(&value);
    if (light_native_model_load_with_kv_capacity(&value, path, 512) != LIGHT_OK)
      throw std::runtime_error("model load");
  }
  ~model() { light_native_model_free(&value); }
};
bool supported(unsigned t) { return t == 8 || t == 12 || t == 13 || t == 14 || t == 20 || t == 23; }
light_status mmv(unsigned type,float *out,const void *packed,const void *weights,unsigned n,unsigned k) {
  switch(type) {
    case 8:return light_q8_q8_matvec_launch(out,packed,weights,n,k,nullptr);
    case 12:return light_q4k_q8_matvec_launch(out,packed,weights,n,k,nullptr);
    case 13:return light_q5k_q8_matvec_launch(out,packed,weights,n,k,nullptr);
    case 14:return light_q6k_q8_matvec_launch(out,packed,weights,n,k,nullptr);
    case 20:return light_iq4nl_q8_matvec_launch(out,packed,weights,n,k,nullptr);
    case 23:return light_iq4xs_q8_matvec_launch(out,packed,weights,n,k,nullptr);
    default:return LIGHT_ERR_ARGUMENT;
  }
}
void mmv_stream(light_native_model &m) {
  std::map<unsigned,std::unique_ptr<buffer>> inputs;
  std::vector<unsigned> indices;
  uint64_t bytes=0;
  for(unsigned i=0;i<m.inventory.tensor_count;++i) {
    const auto &t=m.inventory.tensors[i];
    if(t.n_dims!=2 || !supported(t.ggml_type) || t.dims[0]%512 || t.role==LIGHT_GGUF_ROLE_TOKEN_EMBEDDING)continue;
    indices.push_back(i);bytes+=t.byte_size;
    const unsigned k=(unsigned)t.dims[0];
    if(inputs.count(k))continue;
    std::vector<float> input(k);
    for(unsigned j=0;j<k;++j)input[j]=(int)(j%97)/48.0f-1.0f;
    buffer x(k*4);auto packed=std::make_unique<buffer>(light_mmq_q8_1_bytes(k,1));
    hip(hipMemcpy(x.p,input.data(),k*4,hipMemcpyHostToDevice));
    if(light_q8_1_ds4_pack(packed->p,(float *)x.p,1,k,nullptr)!=LIGHT_OK)throw std::runtime_error("pack");
    hip(hipDeviceSynchronize());inputs.emplace(k,std::move(packed));
  }
  buffer output(248320*4);
  auto pass=[&] {
    for(unsigned i:indices) {
      const auto &t=m.inventory.tensors[i];
      if(mmv(t.ggml_type,(float *)output.p,inputs.at((unsigned)t.dims[0])->p,
          light_native_tensor_device(&m,i),(unsigned)t.dims[1],(unsigned)t.dims[0])!=LIGHT_OK)
        throw std::runtime_error("stream launch");
    }
  };
  for(int i=0;i<3;++i)pass();hip(hipDeviceSynchronize());
  hipEvent_t start,stop;hip(hipEventCreate(&start));hip(hipEventCreate(&stop));
  for(int trial=0;trial<6;++trial) {
    const auto wall_start=std::chrono::steady_clock::now();
    hip(hipEventRecord(start));for(int i=0;i<10;++i)pass();
    hip(hipEventRecord(stop));hip(hipEventSynchronize(stop));
    float ms;hip(hipEventElapsedTime(&ms,start,stop));
    const double wall_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-wall_start).count()/10;
    std::cout<<nlohmann::json{{"trial",trial},{"ms",ms/10},{"wall_ms",wall_ms},{"weight_bytes",bytes},{"matrices",indices.size()}}.dump()<<std::endl;
  }
  hip(hipEventDestroy(start));hip(hipEventDestroy(stop));
}
uint64_t hash(const std::vector<float> &values) {
  uint64_t result = 14695981039346656037ull;
  const auto *bytes = reinterpret_cast<const unsigned char *>(values.data());
  for (size_t i = 0; i < values.size() * sizeof(float); ++i) result = (result ^ bytes[i]) * 1099511628211ull;
  return result;
}
void q6_head(light_native_model &m) {
  const auto index=m.plan.global_index[LIGHT_GGUF_ROLE_OUTPUT];
  if(index<0)throw std::runtime_error("output tensor");
  const void *w=light_native_tensor_device(&m,index);
  constexpr unsigned k=5120,n=248320;
  std::vector<float> input(2*k),a(2*n),b(2*n);
  for(unsigned i=0;i<input.size();++i)input[i]=(int)(i%97)/48.0f-1.0f;
  buffer x(input.size()*4),packed(light_mmq_q8_1_bytes(k,2)),out(a.size()*4);
  hip(hipMemcpy(x.p,input.data(),input.size()*4,hipMemcpyHostToDevice));
  auto launch=[&](bool shared) {
    if(shared) {
      if(light_q8_1_ds4_pack(packed.p,(float *)x.p,2,k,nullptr)!=LIGHT_OK ||
          light_q6k_q8_matvec_rows2_launch((float *)out.p,packed.p,w,n,k,nullptr)!=LIGHT_OK)
        throw std::runtime_error("shared head");
      return;
    }
    for(unsigned row=0;row<2;++row)
      if(light_q8_1_ds4_pack(packed.p,(float *)x.p+row*k,1,k,nullptr)!=LIGHT_OK ||
          light_q6k_q8_matvec_launch((float *)out.p+row*n,packed.p,w,n,k,nullptr)!=LIGHT_OK)
        throw std::runtime_error("baseline head");
  };
  launch(false);hip(hipMemcpy(a.data(),out.p,a.size()*4,hipMemcpyDeviceToHost));
  launch(true);hip(hipMemcpy(b.data(),out.p,b.size()*4,hipMemcpyDeviceToHost));
  if(std::memcmp(a.data(),b.data(),a.size()*4))throw std::runtime_error("B2 head mismatch");
  hipEvent_t start,stop;hip(hipEventCreate(&start));hip(hipEventCreate(&stop));
  for(unsigned trial=0;trial<6;++trial)for(unsigned side=0;side<2;++side) {
    const bool shared=(side+trial)%2;
    for(unsigned i=0;i<5;++i)launch(shared);
    hip(hipEventRecord(start));
    for(unsigned i=0;i<30;++i)launch(shared);
    hip(hipEventRecord(stop));hip(hipEventSynchronize(stop));
    float ms;hip(hipEventElapsedTime(&ms,start,stop));
    std::cout<<nlohmann::json{{"trial",trial},{"shared",shared},{"ms",ms/30},{"hash",hash(a)}}.dump()<<std::endl;
  }
  hip(hipEventDestroy(start));hip(hipEventDestroy(stop));
}
}

int main(int argc, char **argv) {
  try {
    if (argc < 2 || argc > 3) throw std::runtime_error("usage: bench_mmq_shapes MODEL [q6-head|mmv]");
    model m(argv[1]);
    if(argc==3 && std::strcmp(argv[2],"mmv-stream")==0) {mmv_stream(m.value);return 0;}
    const bool matvec=argc==3 && std::strcmp(argv[2],"mmv")==0;
    if(argc==3 && !matvec) {q6_head(m.value);return 0;}
    auto *ctx = light_mmq_context_create();
    if (!ctx) throw std::runtime_error("MMQ context");
    using key = std::tuple<unsigned, uint64_t, uint64_t>;
    std::map<key, std::pair<unsigned, unsigned>> shapes;
    for (unsigned i = 0; i < m.value.inventory.tensor_count; ++i) {
      const auto &t = m.value.inventory.tensors[i];
      if (t.n_dims != 2 || !supported(t.ggml_type) || t.dims[0] % 256 || t.role == LIGHT_GGUF_ROLE_TOKEN_EMBEDDING) continue;
      auto &entry = shapes[{t.ggml_type, t.dims[0], t.dims[1]}];
      if (!entry.second) entry.first = i;
      ++entry.second;
    }
    hipEvent_t start, stop;
    hip(hipEventCreate(&start)); hip(hipEventCreate(&stop));
    for (const auto &entry : shapes) {
      const auto &t = m.value.inventory.tensors[entry.second.first];
      const auto type = static_cast<light_mmq_type>(t.ggml_type);
      light_mmq_matrix matrix{light_native_tensor_device(&m.value, entry.second.first),
          (int64_t)t.dims[0], (int64_t)t.dims[1], (int64_t)(t.byte_size / t.dims[1])};
      for (int rows : matvec ? std::vector<int>{1} : std::vector<int>{16,64,512}) {
        std::vector<float> input(rows * t.dims[0]), output(rows * t.dims[1]);
        uint32_t rng = 1967;
        for (auto &v : input) { rng = rng * 1664525u + 1013904223u; v = (int32_t)(rng >> 8) / 8388608.0f - 1.0f; }
        buffer x(input.size() * 4), packed(light_mmq_q8_1_bytes(t.dims[0], rows)), y(output.size() * 4);
        hip(hipMemcpy(x.p, input.data(), input.size() * 4, hipMemcpyHostToDevice));
        const int pack_status=matvec
            ? (int)light_q8_1_ds4_pack(packed.p,(float *)x.p,rows,(uint32_t)t.dims[0],nullptr)
            : light_mmq_pack_q8_1(type,(float *)x.p,packed.p,t.dims[0],rows,nullptr);
        if(pack_status)throw std::runtime_error("pack");
        auto launch = [&] {
          if(matvec) {
            light_status status=LIGHT_ERR_ARGUMENT;
            switch(type) {
              case LIGHT_MMQ_Q8_0:status=light_q8_q8_matvec_launch((float *)y.p,packed.p,matrix.weights_device,(uint32_t)matrix.m,(uint32_t)matrix.k,nullptr);break;
              case LIGHT_MMQ_Q4_K:status=light_q4k_q8_matvec_launch((float *)y.p,packed.p,matrix.weights_device,(uint32_t)matrix.m,(uint32_t)matrix.k,nullptr);break;
              case LIGHT_MMQ_Q5_K:status=light_q5k_q8_matvec_launch((float *)y.p,packed.p,matrix.weights_device,(uint32_t)matrix.m,(uint32_t)matrix.k,nullptr);break;
              case LIGHT_MMQ_Q6_K:status=light_q6k_q8_matvec_launch((float *)y.p,packed.p,matrix.weights_device,(uint32_t)matrix.m,(uint32_t)matrix.k,nullptr);break;
              case LIGHT_MMQ_IQ4_NL:status=light_iq4nl_q8_matvec_launch((float *)y.p,packed.p,matrix.weights_device,(uint32_t)matrix.m,(uint32_t)matrix.k,nullptr);break;
              case LIGHT_MMQ_IQ4_XS:status=light_iq4xs_q8_matvec_launch((float *)y.p,packed.p,matrix.weights_device,(uint32_t)matrix.m,(uint32_t)matrix.k,nullptr);break;
              default:break;
            }
            if(status!=LIGHT_OK)throw std::runtime_error("matvec launch");
            return;
          }
          if (light_mmq_launch_packed(ctx, type, &matrix, packed.p, (float *)y.p, rows, nullptr)) throw std::runtime_error("launch");
        };
        for (int i = 0; i < 5; ++i) launch();
        hip(hipDeviceSynchronize());
        std::vector<float> times;
        for (int trial = 0; trial < 5; ++trial) {
          hip(hipEventRecord(start));
          for (int i = 0; i < 20; ++i) launch();
          hip(hipEventRecord(stop)); hip(hipEventSynchronize(stop));
          float ms = 0; hip(hipEventElapsedTime(&ms, start, stop)); times.push_back(ms / 20);
        }
        std::sort(times.begin(), times.end());
        hip(hipMemcpy(output.data(), y.p, output.size() * 4, hipMemcpyDeviceToHost));
        std::cout << nlohmann::json{{"type", t.ggml_type}, {"k", t.dims[0]}, {"m", t.dims[1]},
            {"rows", rows}, {"count", entry.second.second}, {"tensor", t.name},
            {"ms", times[2]}, {"hash", hash(output)}}.dump() << std::endl;
      }
    }
    hip(hipEventDestroy(start)); hip(hipEventDestroy(stop)); light_mmq_context_destroy(ctx);
    return 0;
  } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
