#ifndef LIGHT_SAMPLING_H
#define LIGHT_SAMPLING_H

#include <cstdint>
#include <random>
#include <unordered_set>
#include <vector>
#include "light_gpu_topk.h"

namespace light::sampling {

struct options {
  double temperature = 1.0;
  double top_p = 0.95;
  uint32_t top_k = 20;
  double presence_penalty = 0.0;
};

struct candidate {
  uint32_t token;
  double probability;
};
using distribution = std::vector<candidate>;
using history = std::unordered_set<uint32_t>;

// Zero top_k means the complete vocabulary. Probabilities have unique token IDs.
bool build_distribution(const float *logits, uint32_t vocabulary,
                        const options &config, const history &generated,
                        distribution &out);
bool normalize(distribution &weights);
bool valid(const distribution &values, uint32_t vocabulary);
double probability(const distribution &values, uint32_t token);
double acceptance_probability(const distribution &target,
                              const distribution &proposal, uint32_t token);
bool residual(const distribution &target, const distribution &proposal,
              distribution &out);
uint32_t draw(const distribution &values, std::mt19937_64 &rng);

struct proposal {
  uint32_t token;
  distribution probabilities;
};
struct verification {
  uint32_t accepted = 0;
  uint32_t next_token = 0;
};

// Row i predicts proposal i. The last row predicts the full-acceptance bonus.
// History already includes the pending anchor. On failure RNG/result do not change.
bool verify_chain(const float *target_logits, uint32_t vocabulary, uint32_t target_rows,
                  const std::vector<proposal> &draft, const options &config,
                  const history &generated, std::mt19937_64 &rng,
                  verification &result);
// Process an already-ranked top-k list. Penalties and top-k selection precede
// this function; it applies temperature and nucleus truncation in double.
bool process_top_scores(const light_topk_entry *scores, uint32_t count,
                         double temperature, double top_p, distribution &out);
bool verify_distributions(const std::vector<distribution> &target,
    const std::vector<proposal> &draft, uint32_t vocabulary,
    std::mt19937_64 &rng, verification &result);

} // namespace light::sampling
#endif
