#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "light_dflash.h"
#include "light_speculative.h"
#include "light_stream.h"
#include <hip/hip_runtime.h>
#include <json.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using json = nlohmann::json;
using timer = std::chrono::steady_clock;
constexpr uint32_t vocab = 248320, maximum = 64;
void check(light_status s, const char *what) {
  if (s != LIGHT_OK) throw std::runtime_error(std::string(what) + ": " + light_status_string(s));
}
void hip(hipError_t s) { if (s != hipSuccess) throw std::runtime_error(hipGetErrorString(s)); }
double ms(timer::time_point start) { return std::chrono::duration<double, std::milli>(timer::now()-start).count(); }
void emit(const json &j) { std::cout << j.dump() << std::endl; }
struct resources {
  light_native_model model{};
  light_dflash *draft = nullptr;
  light_speculative *spec[2]{};
  light_gpu_topk *topk = nullptr;
  void *prefill = nullptr;
  resources() { light_native_model_init(&model); }
  ~resources() {
    (void)hipStreamSynchronize((hipStream_t)light_stream_resolve(nullptr));
    light_dflash_free(draft);
    for (auto *s : spec) light_speculative_free(s);
    light_gpu_topk_free(topk); (void)hipFree(prefill);
    light_native_model_free(&model);
  }
};
struct request {
  std::vector<uint32_t> prompt, generated, input;
  std::vector<light::sampling::proposal> proposals;
  light::sampling::history history;
  std::mt19937_64 rng{20260919};
  uint32_t rows = 0;
  bool stopped = false;
  double completion_ms = 0;
};
}
int main(int argc, char **argv) {
  try {
    if (argc < 6 || argc > 11) throw std::runtime_error(
        "bench_dflash_pair TARGET DRAFT CONFIG FIXTURES MODE(serial|pair|check) [WIDTH=16] [TOKENS=256] [TEMP=.7] [IGNORE_EOS=0]");
    const std::string mode = argv[5];
    const uint32_t width = argc > 6 ? std::stoul(argv[6]) : 16;
    const uint32_t limit = argc > 7 ? std::stoul(argv[7]) : 256;
    const double temperature = argc > 8 ? std::stod(argv[8]) : .7;
    const bool ignore_eos = argc > 9 && std::stoi(argv[9]);
    const double draft_presence = argc > 10 ? std::stod(argv[10]) : 0;
    if ((mode != "serial" && mode != "pair" && mode != "check") ||
        width < 2 || width > 32 || limit < 2 || limit > 8192)
      throw std::runtime_error("invalid bounds or mode");
    json fixture; std::ifstream(argv[4]) >> fixture;
    request req[2];
    for (uint32_t i=0; i<2; ++i) {
      req[i].prompt = fixture.at("fixtures").at(i).at("token_ids").get<std::vector<uint32_t>>();
      if (req[i].prompt.empty() || req[i].prompt.size()+limit+width >= 32768)
        throw std::runtime_error("prompt bounds");
    }
    resources r;
    check(light_native_model_load_with_kv_capacity(&r.model, argv[1], 65536), "target load");
    check(light_dflash_load(&r.draft, argv[2], argv[3], &r.model, maximum), "draft load");
    check(light_dflash_select_cache(r.draft, 1), "allocate second cache");
    for (auto &s : r.spec) check(light_speculative_create(&s, maximum), "spec buffers");
    check(light_gpu_topk_create(&r.topk, maximum), "topk buffers");
    const uint64_t logit_bytes = (uint64_t)maximum*vocab*4;
    hip(hipMalloc(&r.prefill, logit_bytes + 5ull*maximum*5120*4));
    light_executor_block_output prefill{(float *)r.prefill,
      (float *)((unsigned char *)r.prefill+logit_bytes),maximum};
    light_executor e{}; check(light_executor_bind(&e, &r.model, 2), "bind");
    const light::sampling::options sampling{temperature,.95,20,1.5};
    std::vector<float> logits(vocab);
    std::vector<uint32_t> seen(vocab);
    emit({{"kind","config"},{"mode",mode},{"width",width},{"limit",limit},
          {"temperature",temperature},{"ignore_eos",ignore_eos},
          {"draft_presence",draft_presence},
          {"prompt_tokens",{req[0].prompt.size(),req[1].prompt.size()}}});
    const auto full_start = timer::now();
    for (uint32_t i=0; i<2; ++i) {
      auto &q=req[i];
      check(light_dflash_select_cache(r.draft,i),"select prefill"); light_dflash_reset(r.draft);
      for (uint32_t done=0; done<q.prompt.size();) {
        const uint32_t count=std::min(maximum,(uint32_t)q.prompt.size()-done);
        prefill.first_logit_row = done+count == q.prompt.size() ? count-1 : count;
        check(light_executor_forward_block(&e,i,q.prompt.data()+done,count,&prefill),"prefill");
        check(light_dflash_append(r.draft,prefill.device_features,maximum,count),"prefill append");
        done+=count;
        if (done==q.prompt.size()) hip(hipMemcpy(logits.data(),prefill.device_logits+(uint64_t)(count-1)*vocab,vocab*4,hipMemcpyDeviceToHost));
      }
      light::sampling::distribution p;
      if (!light::sampling::build_distribution(logits.data(),vocab,sampling,{},p)) throw std::runtime_error("first distribution");
      const uint32_t anchor=light::sampling::draw(p,q.rng);
      q.generated.push_back(anchor); q.history.insert(anchor);
      q.stopped=!ignore_eos && (anchor==248044 || anchor==248046);
    }
    const double prefill_ms=ms(full_start);
    double draft_ms=0,verify_ms=0,finish_ms=0;
    uint64_t accepted_total=0,proposed_total=0,paired_steps=0,cycles=0;
    json checks=json::array();
    const auto decode_start=timer::now();
    for (;;) {
      std::vector<uint32_t> active;
      for (uint32_t i=0;i<2;++i) if (!req[i].stopped && req[i].generated.size()<limit) active.push_back(i);
      if (active.empty()) break;
      if (mode=="serial") active.resize(1);
      auto stage=timer::now();
      for (auto i:active) req[i].rows=std::min(width,limit-(uint32_t)req[i].generated.size()+1);
      const bool pair_draft = active.size()==2 && !std::getenv("LIGHT_PAIR_SERIAL_DRAFT");
      std::vector<light::sampling::proposal> reference_proposals[2];
      std::mt19937_64 reference_rng[2] = {req[0].rng, req[1].rng};
      if (pair_draft && mode=="check" && cycles<4) {
        for (auto i:active) {
          check(light_dflash_select_cache(r.draft,i),"select reference draft");
          check(light_dflash_propose(r.draft,req[i].generated.back(),req[i].rows,
              temperature,reference_rng[i],reference_proposals[i],draft_presence,&req[i].history),"reference draft");
        }
      }
      if (pair_draft) {
        const uint32_t anchors[2]={req[0].generated.back(),req[1].generated.back()};
        const uint32_t counts[2]={req[0].rows,req[1].rows};
        const double temperatures[2]={temperature,temperature};
        std::mt19937_64 *rngs[2]={&req[0].rng,&req[1].rng};
        std::vector<light::sampling::proposal> proposals[2];
        const double penalties[2]={draft_presence,draft_presence};
        const light::sampling::history *histories[2]={&req[0].history,&req[1].history};
        check(light_dflash_propose_pair(r.draft,anchors,counts,temperatures,rngs,proposals,penalties,histories),"pair draft");
        for (auto i:active) req[i].proposals=std::move(proposals[i]);
      }
      for (auto i:active) {
        auto &q=req[i];
        if (!pair_draft) {
          check(light_dflash_select_cache(r.draft,i),"select draft");
          check(light_dflash_propose(r.draft,q.generated.back(),q.rows,temperature,q.rng,q.proposals,draft_presence,&q.history),"propose");
        }
        if (!reference_proposals[i].empty()) {
          bool exact=reference_rng[i]==q.rng;
          for (uint32_t j=0;j<q.proposals.size();++j) {
            const auto &a=q.proposals[j], &b=reference_proposals[i][j];
            exact &= a.token==b.token && a.probabilities.size()==b.probabilities.size();
            for (uint32_t k=0;k<a.probabilities.size() && exact;++k)
              exact &= a.probabilities[k].token==b.probabilities[k].token && a.probabilities[k].probability==b.probabilities[k].probability;
          }
          checks.push_back({{"cycle",cycles},{"request",i},{"draft_exact",exact}});
        }
        q.input={q.generated.back()}; for (auto &p:q.proposals) q.input.push_back(p.token);
      }
      draft_ms+=ms(stage); stage=timer::now();
      const light_executor_block_output *out[2]{};
      const uint32_t sequences[2]={0,1},counts[2]={req[0].rows,req[1].rows};
      const uint32_t *inputs[2]={req[0].input.data(),req[1].input.data()};
      std::vector<float> reference[2], reference_features[2];
      if (mode=="check" && active.size()==2 && cycles<4) {
        for (auto i:active) {
          check(light_speculative_verify(r.spec[i],&e,i,inputs[i],counts[i],&out[i]),"reference verify");
          reference[i].resize((uint64_t)counts[i]*vocab);
          reference_features[i].resize(5ull*maximum*5120);
          hip(hipMemcpy(reference[i].data(),out[i]->device_logits,reference[i].size()*4,hipMemcpyDeviceToHost));
          hip(hipMemcpy(reference_features[i].data(),out[i]->device_features,reference_features[i].size()*4,hipMemcpyDeviceToHost));
          check(light_speculative_abort(r.spec[i]),"reference abort");
        }
      }
      if (active.size()==2) {
        check(light_speculative_verify_pair(r.spec,&e,sequences,inputs,counts,out),"pair verify"); ++paired_steps;
      } else {
        const auto i=active.front();
        check(light_speculative_verify(r.spec[i],&e,i,inputs[i],counts[i],&out[i]),"single verify");
      }
      verify_ms+=ms(stage); stage=timer::now();
      for (auto i:active) {
        auto &q=req[i];
        if (!reference[i].empty()) {
          std::vector<float> actual(reference[i].size()), features(reference_features[i].size());
          hip(hipMemcpy(actual.data(),out[i]->device_logits,actual.size()*4,hipMemcpyDeviceToHost));
          hip(hipMemcpy(features.data(),out[i]->device_features,features.size()*4,hipMemcpyDeviceToHost));
          uint64_t different=0, feature_different=0; double max_error=0;
          for (size_t j=0;j<actual.size();++j) {
            if (!std::isfinite(actual[j])) throw std::runtime_error("nonfinite pair logits");
            different+=actual[j]!=reference[i][j];
            max_error=std::max(max_error,std::abs((double)actual[j]-reference[i][j]));
          }
          for (uint32_t tap=0;tap<5;++tap) for(uint32_t j=0;j<q.rows*5120;++j) {
            const size_t at=(uint64_t)tap*maximum*5120+j;
            feature_different+=features[at]!=reference_features[i][at];
          }
          checks.push_back({{"cycle",cycles},{"request",i},{"different_logits",different},
            {"max_logit_error",max_error},{"different_features",feature_different}});
        }
        std::fill(seen.begin(),seen.end(),UINT32_MAX);
        for (auto t:q.history) seen[t]=0;
        for (uint32_t j=0;j<q.proposals.size();++j) seen[q.proposals[j].token]=std::min(seen[q.proposals[j].token],j+1);
        const light_topk_entry *ranked=nullptr;
        check(light_gpu_topk_read(r.topk,out[i]->device_logits,q.rows,20,seen.data(),1.5,&ranked),"topk");
        std::vector<light::sampling::distribution> probabilities(q.rows);
        for (uint32_t row=0;row<q.rows;++row)
          if (!light::sampling::process_top_scores(ranked+row*20,20,temperature,.95,probabilities[row])) throw std::runtime_error("target distribution");
        light::sampling::verification result;
        if (!light::sampling::verify_distributions(probabilities,q.proposals,vocab,q.rng,result)) throw std::runtime_error("rejection sampling");
        uint32_t accepted=0;
        for (uint32_t j=0;j<=result.accepted && q.generated.size()<limit && !q.stopped;++j) {
          const auto t=j<result.accepted?q.proposals[j].token:result.next_token;
          q.generated.push_back(t); q.history.insert(t); accepted+=j<result.accepted;
          q.stopped=!ignore_eos && (t==248044 || t==248046);
        }
        check(light_speculative_commit(r.spec[i],1+accepted),"commit");
        check(light_dflash_select_cache(r.draft,i),"select append");
        check(light_dflash_append(r.draft,out[i]->device_features,maximum,1+accepted),"append");
        if (light_dflash_position(r.draft)!=e.context[i]) throw std::runtime_error("position mismatch");
        accepted_total+=result.accepted; proposed_total+=q.rows-1;
        if (q.stopped || q.generated.size()==limit) q.completion_ms=ms(full_start);
      }
      finish_ms+=ms(stage); ++cycles;
    }
    const double decode_ms=ms(decode_start),full_ms=ms(full_start);
    const size_t generated=req[0].generated.size()+req[1].generated.size();
    emit({{"kind","result"},{"mode",mode},{"prefill_ms",prefill_ms},{"decode_ms",decode_ms},{"full_ms",full_ms},
      {"decode_tok_s",(generated-2)*1000/decode_ms},{"full_tok_s",generated*1000/full_ms},
      {"draft_ms",draft_ms},{"verify_ms",verify_ms},{"finish_ms",finish_ms},{"checks",checks},
      {"paired_steps",paired_steps},{"cycles",cycles},{"accepted",accepted_total},{"proposed",proposed_total},
      {"completion_ms",{req[0].completion_ms,req[1].completion_ms}},
      {"token_ids",{req[0].generated,req[1].generated}},{"stopped",{req[0].stopped,req[1].stopped}}});
    return 0;
  } catch (const std::exception &e) { emit({{"kind","error"},{"message",e.what()}}); return 1; }
}
