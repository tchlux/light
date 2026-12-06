#include "light_gpu_topk.h"
#include "light_sampling.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {
constexpr uint32_t vocab = 248320, rows = 5;
void require(bool ok, const char *message) {
  if (ok) return;
  std::fprintf(stderr, "FAIL %s\n", message); std::exit(1);
}
void hip(hipError_t status) { require(status == hipSuccess, hipGetErrorString(status)); }
}
int main() {
  hip(hipSetDevice(0));
  light_gpu_topk *context = nullptr;
  require(light_gpu_topk_create(&context, rows) == LIGHT_OK, "create");
  std::vector<float> logits((uint64_t)rows * vocab);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t i = 0; i < vocab; ++i)
      logits[(uint64_t)r * vocab + i] = (float)((int)((i * 1103515245u + r * 7919u) % 997u) - 498) * .015625f;
  std::vector<uint32_t> seen(vocab, UINT32_MAX);
  const light::sampling::history initial{3, 35, 100, 4708, 22117, 248319};
  for (auto token : initial) seen[token] = 0;
  std::vector<light::sampling::proposal> draft;
  for (uint32_t r = 0; r < rows - 1; ++r) {
    const uint32_t token = r * 4567 + 53;
    seen[token] = std::min(seen[token], r + 1);
    draft.push_back({token, {{token, .75}, {3, .25}}});
  }
  float *device = nullptr;
  hip(hipMalloc((void **)&device, logits.size() * 4));
  hip(hipMemcpy(device, logits.data(), logits.size() * 4, hipMemcpyHostToDevice));
  for (uint32_t k : {1u, 16u, 20u, 32u}) for (double penalty : {0.0, 1.7, -1.2}) {
    const light_topk_entry *ranked = nullptr;
    require(light_gpu_topk_read(context, device, rows, k, seen.data(), penalty, &ranked) == LIGHT_OK, "read");
    std::vector<light::sampling::distribution> processed(rows);
    const light::sampling::options config{.7, .95, k, penalty};
    light::sampling::history prefix = initial;
    for (uint32_t row = 0; row < rows; ++row) {
      light::sampling::distribution expected;
      require(light::sampling::build_distribution(logits.data() + (uint64_t)row * vocab,
            vocab, config, prefix, expected), "CPU distribution");
      require(light::sampling::process_top_scores(ranked + row * k, k, .7, .95, processed[row]), "GPU distribution");
      require(expected.size() == processed[row].size(), "support size");
      for (uint32_t i = 0; i < expected.size(); ++i) {
        require(expected[i].token == processed[row][i].token, "top-k ID and tie order");
        require(expected[i].probability == processed[row][i].probability, "probability exactly equal");
      }
      if (row < draft.size()) prefix.insert(draft[row].token);
    }
    for (uint32_t seed = 0; seed < 100; ++seed) {
      std::mt19937_64 a(seed), b(seed);
      light::sampling::verification x, y;
      require(light::sampling::verify_chain(logits.data(), vocab, rows, draft, config, initial, a, x), "raw verify");
      require(light::sampling::verify_distributions(processed, draft, vocab, b, y), "processed verify");
      require(x.accepted == y.accepted && x.next_token == y.next_token && a == b, "same result and RNG");
    }
  }
  // Ordinary rows have unrelated histories and may truncate a common GPU
  // shortlist to different k. Check exact probabilities and subsequent RNG.
  const double penalties[rows] = {1.7, -1.2, 0.0, -0.25, 1.0};
  const uint32_t counts[rows] = {1, 7, 32, 20, 3};
  std::vector<uint32_t> bits(rows * LIGHT_TOPK_HISTORY_WORDS);
  light::sampling::history histories[rows];
  for (uint32_t row = 0; row < rows; ++row)
    for (uint32_t token = row * 3; token < vocab; token += 31 + row) {
      histories[row].insert(token);
      bits[row * LIGHT_TOPK_HISTORY_WORDS + token / 32] |= 1u << (token % 32);
    }
  const light_topk_entry *batch = nullptr;
  uint32_t invalid = UINT32_MAX;
  require(light_gpu_topk_read_batch(context, device, rows, 32, bits.data(), penalties,
                                    &batch, &invalid) == LIGHT_OK && !invalid, "batch read");
  for (uint32_t row = 0; row < rows; ++row) {
    const light::sampling::options config{row ? .7 : 0.0, .93, counts[row], penalties[row]};
    light::sampling::distribution cpu, gpu;
    require(light::sampling::build_distribution(logits.data() + (uint64_t)row * vocab, vocab,
                                                config, histories[row], cpu), "CPU ordinary distribution");
    require(light::sampling::process_top_scores(batch + row * 32, counts[row], config.temperature,
                                                config.top_p, gpu), "GPU ordinary distribution");
    require(cpu.size() == gpu.size(), "ordinary support size");
    for (size_t i = 0; i < cpu.size(); ++i)
      require(cpu[i].token == gpu[i].token && cpu[i].probability == gpu[i].probability,
              "ordinary support and probability");
    std::mt19937_64 a(row), b(row);
    require(light::sampling::draw(cpu, a) == light::sampling::draw(gpu, b) && a == b, "ordinary RNG");
  }
  float nan = std::numeric_limits<float>::quiet_NaN();
  hip(hipMemcpy(device + 17, &nan, 4, hipMemcpyHostToDevice));
  const light_topk_entry *ranked = nullptr;
  require(light_gpu_topk_read(context, device, rows, 20, nullptr, 0, &ranked) == LIGHT_ERR_FORMAT, "nonfinite rejection");
  hip(hipMemcpy(device + 3 * vocab + 1200, &nan, 4, hipMemcpyHostToDevice));
  require(light_gpu_topk_read_batch(context, device, rows, 32, nullptr, penalties, &batch, &invalid)
          == LIGHT_OK && invalid == 9, "nonfinite isolates affected ordinary rows");
  (void)hipFree(device);
  light_gpu_topk_free(context);
  std::puts("gpu_topk: exact CPU probability, tie, prefix penalty, residual and RNG parity pass");
}
