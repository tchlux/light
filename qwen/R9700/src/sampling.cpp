#include "light_sampling.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace light::sampling {

bool normalize(distribution &values) {
  double total = 0.0;
  std::unordered_set<uint32_t> seen;
  for (const auto &v : values) {
    if (!std::isfinite(v.probability) || v.probability < 0.0 ||
        !seen.insert(v.token).second)
      return false;
    total += v.probability;
  }
  if (!(total > 0.0) || !std::isfinite(total)) return false;
  values.erase(std::remove_if(values.begin(), values.end(),
                             [](const candidate &v) { return v.probability == 0.0; }),
               values.end());
  for (auto &v : values) v.probability /= total;
  return true;
}

bool valid(const distribution &values, uint32_t vocabulary) {
  double total = 0.0;
  std::unordered_set<uint32_t> seen;
  for (const auto &v : values) {
    if (v.token >= vocabulary || !std::isfinite(v.probability) ||
        v.probability <= 0.0 || !seen.insert(v.token).second)
      return false;
    total += v.probability;
  }
  return !values.empty() && std::abs(total - 1.0) <= 1e-10;
}

bool build_distribution(const float *logits, uint32_t vocabulary,
                        const options &config, const history &generated,
                        distribution &out) {
  if (!logits || !vocabulary || !std::isfinite(config.temperature) ||
      config.temperature < 0.0 || !std::isfinite(config.top_p) ||
      config.top_p <= 0.0 || config.top_p > 1.0 ||
      !std::isfinite(config.presence_penalty))
    return false;
  const uint32_t k = config.temperature == 0.0 ? 1u :
      config.top_k ? std::min(config.top_k, vocabulary) : vocabulary;
  distribution values;
  values.reserve(k);
  // Dense membership makes the vocabulary scan linear in memory. Hash lookup
  // per vocabulary entry dominated stochastic verification with long histories.
  std::vector<uint8_t> penalized;
  if (config.presence_penalty != 0.0 && !generated.empty()) {
    penalized.resize(vocabulary, 0);
    for (uint32_t token : generated)
      if (token < vocabulary) penalized[token] = 1;
  }
  const auto better = [](const candidate &a, const candidate &b) {
    return a.probability > b.probability ||
           (a.probability == b.probability && a.token < b.token);
  };
  for (uint32_t token = 0; token < vocabulary; ++token) {
    if (!std::isfinite(logits[token])) return false;
    const double score = logits[token] -
        (!penalized.empty() && penalized[token]
             ? config.presence_penalty : 0.0);
    if (!std::isfinite(score)) return false;
    const candidate item{token, score};
    if (values.size() == k && !better(item, values.front())) continue;
    if (values.size() == k) {
      std::pop_heap(values.begin(), values.end(), better);
      values.pop_back();
    }
    values.push_back(item);
    std::push_heap(values.begin(), values.end(), better);
  }
  std::sort(values.begin(), values.end(), better);
  if (k == 1u) {
    values.front().probability = 1.0;
    out = std::move(values);
    return true;
  }
  const double maximum = values.front().probability;
  double total = 0.0;
  for (auto &v : values) {
    v.probability = std::exp((v.probability - maximum) / config.temperature);
    total += v.probability;
  }
  double kept = 0.0;
  size_t count = 0;
  do { kept += values[count++].probability; }
  while (count < values.size() && kept < total * config.top_p);
  values.resize(count);
  if (!normalize(values)) return false;
  out = std::move(values);
  return true;
}

double probability(const distribution &values, uint32_t token) {
  for (const auto &v : values)
    if (v.token == token) return v.probability;
  return 0.0;
}

double acceptance_probability(const distribution &target,
                              const distribution &proposal, uint32_t token) {
  const double q = probability(proposal, token);
  return q > 0.0 ? std::min(1.0, probability(target, token) / q) : 0.0;
}

bool residual(const distribution &target, const distribution &proposal,
              distribution &out) {
  distribution values;
  values.reserve(target.size());
  for (const auto &p : target) {
    const double weight = p.probability - probability(proposal, p.token);
    if (weight > 0.0) values.push_back({p.token, weight});
  }
  if (!normalize(values)) return false;
  out = std::move(values);
  return true;
}

uint32_t draw(const distribution &values, std::mt19937_64 &rng) {
  if (values.size() == 1) return values.front().token;
  std::vector<double> weights;
  weights.reserve(values.size());
  for (const auto &v : values) weights.push_back(v.probability);
  std::discrete_distribution<size_t> choose(weights.begin(), weights.end());
  return values[choose(rng)].token;
}

bool process_top_scores(const light_topk_entry *scores, uint32_t count,
                         double temperature, double top_p, distribution &out) {
  if (!scores || !count || !std::isfinite(temperature) || temperature < 0 ||
      !std::isfinite(top_p) || top_p <= 0 || top_p > 1) return false;
  distribution weights;
  double total = 0;
  for (uint32_t i = 0; i < count; ++i) {
    if (!std::isfinite(scores[i].score) ||
        (i && (scores[i].score > scores[i-1].score ||
               (scores[i].score == scores[i-1].score && scores[i].token <= scores[i-1].token))))
      return false;
    const double value = temperature == 0 ? (i == 0 ? 1.0 : 0.0) :
        std::exp((scores[i].score - scores[0].score) / temperature);
    weights.push_back({scores[i].token, value});
    total += value;
  }
  double kept = 0;
  size_t size = 0;
  do { kept += weights[size++].probability; }
  while (size < weights.size() && kept < total * top_p);
  weights.resize(size);
  if (!normalize(weights)) return false;
  out = std::move(weights);
  return true;
}

bool verify_distributions(const std::vector<distribution> &target,
    const std::vector<proposal> &draft, uint32_t vocabulary,
    std::mt19937_64 &rng, verification &result) {
  if (target.size() != draft.size() + 1 || !vocabulary) return false;
  for (const auto &p : target) if (!valid(p, vocabulary)) return false;
  for (const auto &q : draft)
    if (!valid(q.probabilities, vocabulary) || !probability(q.probabilities, q.token)) return false;
  auto next_rng = rng;
  distribution corrected;
  for (uint32_t i = 0; i <= draft.size(); ++i) {
    if (i == draft.size()) {
      result = {i, draw(target[i], next_rng)}; rng = next_rng; return true;
    }
    const double accept = acceptance_probability(target[i], draft[i].probabilities, draft[i].token);
    if (accept >= 1.0 || (accept > 0.0 && std::generate_canonical<double, 53>(next_rng) < accept)) continue;
    if (!residual(target[i], draft[i].probabilities, corrected)) return false;
    result = {i, draw(corrected, next_rng)}; rng = next_rng; return true;
  }
  return false;
}

bool verify_chain(const float *target_logits, uint32_t vocabulary, uint32_t target_rows,
                  const std::vector<proposal> &draft, const options &config,
                  const history &generated, std::mt19937_64 &rng,
                  verification &result) {
  if (!target_logits || !vocabulary || draft.size() >= UINT32_MAX ||
      target_rows != draft.size() + 1u) return false;
  for (const auto &q : draft)
    if (q.token >= vocabulary || !valid(q.probabilities, vocabulary) ||
        probability(q.probabilities, q.token) <= 0.0)
      return false;
  auto next_rng = rng;
  history prefix = generated;
  distribution p, corrected;
  for (uint32_t i = 0; i <= draft.size(); ++i) {
    if (!build_distribution(target_logits + static_cast<uint64_t>(i) * vocabulary,
                            vocabulary, config, prefix, p))
      return false;
    if (i == draft.size()) {
      result = {i, draw(p, next_rng)};
      rng = next_rng;
      return true;
    }
    const double accept = acceptance_probability(p, draft[i].probabilities,
                                                 draft[i].token);
    const bool accepted = accept >= 1.0 ||
        (accept > 0.0 && std::generate_canonical<double, 53>(next_rng) < accept);
    if (accepted) {
      prefix.insert(draft[i].token);
      continue;
    }
    if (!residual(p, draft[i].probabilities, corrected)) return false;
    result = {i, draw(corrected, next_rng)};
    rng = next_rng;
    return true;
  }
  return false;
}

} // namespace light::sampling
