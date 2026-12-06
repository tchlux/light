#include "light_copy_draft.h"
#include <numeric>

static bool is_span(const std::vector<light::sampling::proposal> &proposals,
                    unsigned first, unsigned count) {
  if (proposals.size() != count) return false;
  for (unsigned i = 0; i < count; ++i) {
    const auto &p = proposals[i];
    if (p.token != first + i || p.probabilities.size() != 1 ||
        p.probabilities[0].token != p.token || p.probabilities[0].probability != 1) return false;
  }
  return true;
}
int main() {
  std::vector<unsigned> prompt(160);
  std::iota(prompt.begin(), prompt.end(), 0u);
  std::vector<unsigned> output(prompt.begin() + 33, prompt.begin() + 44);
  std::vector<light::sampling::proposal> draft;
  if (!light_copy_draft(prompt, output, 64, draft) || !is_span(draft, 44, 63)) return 1;
  if (light_copy_draft({}, output, 64, draft)) return 2;
  if (light_copy_draft(prompt, {1,2,3,4,5,6,7}, 32, draft)) return 3;
  // The longer of two equal trailing 8-token matches wins.
  auto competing = prompt;
  competing.insert(competing.end(), output.end()-8, output.end());
  competing.insert(competing.end(), 64, 1001);
  if (!light_copy_draft(competing, output, 64, draft) || !is_span(draft, 44, 63)) return 4;
  // Previously committed output is another valid source.
  auto replay = prompt;
  replay.insert(replay.end(), output.begin(), output.end());
  if (!light_copy_draft({}, replay, 64, draft) || !is_span(draft, 44, 63)) return 5;
  std::vector<light::sampling::proposal> learned;
  for (unsigned token = 44; token < 59; ++token) learned.push_back({token, {{token,1.0}}});
  if (!light_copy_draft(prompt, output, 64, draft, &learned) || !is_span(draft, 44, 63)) return 6;
  learned[0] = {1000, {{1000,1.0}}};
  if (light_copy_draft(prompt, output, 64, draft, &learned)) return 7;
  output.assign(prompt.end()-8, prompt.end());
  if (light_copy_draft(prompt, output, 32, draft)) return 8;
  return 0;
}
