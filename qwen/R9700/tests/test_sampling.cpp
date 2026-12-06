#include "light_sampling.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>

using namespace light::sampling;

static void close(double a, double b, double tolerance = 1e-12) {
  assert(std::abs(a - b) <= tolerance);
}

static void distribution_cases() {
  const float logits[] = {2.0f, 1.0f, 1.0f, -1000.0f};
  options config{1.0, 1.0, 0, 0.0};
  distribution p;
  assert(build_distribution(logits, 4, config, {}, p));
  assert(valid(p, 4));
  close(probability(p, 0), std::exp(1.0) / (std::exp(1.0) + 2));
  config.top_k = 2;
  assert(build_distribution(logits, 4, config, {}, p));
  assert(p.size() == 2 && p[0].token == 0 && p[1].token == 1);
  config.top_p = 0.5;
  assert(build_distribution(logits, 4, config, {}, p));
  assert(p.size() == 1 && p[0].token == 0);
  config = {0.0, 1.0, 20, 2.0};
  assert(build_distribution(logits, 4, config, {0}, p));
  assert(p.size() == 1 && p[0].token == 1);
  config.temperature = 1.0;
  config.top_k = 1;
  assert(build_distribution(logits, 4, config, {0}, p));
  assert(p.size() == 1 && p[0].token == 1);
  config.temperature = 1e-300;
  config.top_k = 0;
  assert(build_distribution(logits, 4, config, {}, p));
  assert(valid(p, 4));
  const float bad[] = {0, std::numeric_limits<float>::infinity()};
  assert(!build_distribution(bad, 2, config, {}, p));
  config.top_p = 0;
  assert(!build_distribution(logits, 4, config, {}, p));
}

static void rejection_identity() {
  // Exact finite-support mass enumeration. Includes disjoint and sparse supports.
  const std::array<distribution, 4> cases{{
      {{0, .6}, {1, .3}, {2, .1}}, {{0, .1}, {1, .1}, {3, .8}},
      {{2, 1.0}}, {{0, .25}, {1, .25}, {2, .25}, {3, .25}}}};
  for (const auto &p : cases) for (const auto &q : cases) {
    double reject_mass = 0;
    for (const auto &x : q)
      reject_mass += x.probability * (1 - acceptance_probability(p, q, x.token));
    distribution r;
    if (reject_mass > 1e-14) assert(residual(p, q, r));
    for (uint32_t token = 0; token < 4; ++token) {
      const double accepted = probability(q, token) * acceptance_probability(p, q, token);
      close(accepted + reject_mass * probability(r, token), probability(p, token));
    }
  }
  distribution duplicate{{0, .5}, {0, .5}};
  assert(!valid(duplicate, 4) && !normalize(duplicate));
}

static void prefix_and_bonus() {
  const float rows[] = {2, 1, 0, 2, 1, 0, 2, 1, 0};
  const options config{0.0, 1.0, 3, 4.0};
  std::mt19937_64 rng(74);
  verification result;
  // The anchor 0 is present; draft 1 is accepted, then 2, then bonus 0.
  const std::vector<proposal> drafts{{1, {{1, 1.0}}}, {2, {{2, 1.0}}}};
  assert(verify_chain(rows, 3, 3, drafts, config, {0}, rng, result));
  assert(result.accepted == 2 && result.next_token == 0);
  const std::vector<proposal> wrong{{0, {{0, 1.0}}}, {2, {{2, 1.0}}}};
  assert(verify_chain(rows, 3, 3, wrong, config, {0}, rng, result));
  assert(result.accepted == 0 && result.next_token == 1);
  const auto before = rng;
  result = {17, 18};
  assert(!verify_chain(rows, 3, 2, drafts, config, {0}, rng, result));
  assert(rng == before && result.accepted == 17 && result.next_token == 18);
  const float invalid_rows[] = {2, 1, 0, 0, NAN, 0, 2, 1, 0};
  assert(!verify_chain(invalid_rows, 3, 3, drafts, config, {0}, rng, result));
  assert(rng == before && result.accepted == 17);
}

static void stochastic_chain() {
  // q1 depends on d0, so substituting a different predecessor's q fails this test.
  const options config{0.7, .95, 3, 1.5};
  const distribution q0{{0, .15}, {1, .75}, {2, .10}};
  const std::array<distribution, 3> q1{{
      {{0, .80}, {1, .15}, {2, .05}},
      {{0, .10}, {1, .15}, {2, .75}},
      {{0, .40}, {1, .50}, {2, .10}}}};
  const float logits0[] = {1.4f, 1.1f, .9f};
  const std::array<std::array<float, 3>, 3> logits1{{
      {{.6f, 1.1f, 1.7f}}, {{1.3f, .8f, 1.1f}}, {{1.0f, 1.8f, .2f}}}};
  distribution p0;
  assert(build_distribution(logits0, 3, config, {2}, p0));
  double expected[3][3]{};
  for (uint32_t a = 0; a < 3; ++a) {
    distribution p1;
    assert(build_distribution(logits1[a].data(), 3, config, {2, a}, p1));
    for (uint32_t b = 0; b < 3; ++b)
      expected[a][b] = probability(p0, a) * probability(p1, b);
  }
  uint32_t counts[3][3]{};
  std::mt19937_64 drafting(17), sampling(23);
  constexpr uint32_t trials = 120000;
  for (uint32_t t = 0; t < trials; ++t) {
    const uint32_t a = draw(q0, drafting), b = draw(q1[a], drafting);
    const std::vector<proposal> drafts{{a, q0}, {b, q1[a]}};
    float rows[9];
    std::copy(logits0, logits0 + 3, rows);
    std::copy(logits1[a].begin(), logits1[a].end(), rows + 3);
    std::copy(logits0, logits0 + 3, rows + 6);
    verification result;
    assert(verify_chain(rows, 3, 3, drafts, config, {2}, sampling, result));
    uint32_t first = a, second = b;
    if (result.accepted == 1) second = result.next_token;
    if (result.accepted == 0) {
      first = result.next_token;
      distribution p1;
      assert(build_distribution(logits1[first].data(), 3, config, {2, first}, p1));
      second = draw(p1, sampling);
    }
    ++counts[first][second];
  }
  for (uint32_t a = 0; a < 3; ++a) for (uint32_t b = 0; b < 3; ++b)
    close(static_cast<double>(counts[a][b]) / trials, expected[a][b], .006);
}

int main() {
  distribution_cases();
  rejection_identity();
  prefix_and_bonus();
  stochastic_chain();
  std::puts("sampling: exact mass, history, residual support and stochastic chain pass");
}
