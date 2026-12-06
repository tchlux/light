#pragma once
#include "light_sampling.h"
#include <algorithm>
#include <vector>

// A repeated suffix can supply a cheap speculative continuation. Compare
// complete token IDs and read only this request's prompt and committed output.
inline bool light_copy_draft(const std::vector<uint32_t> &prompt,
    const std::vector<uint32_t> &generated, uint32_t rows,
    std::vector<light::sampling::proposal> &out,
    const std::vector<light::sampling::proposal> *learned = nullptr) {
  constexpr size_t maximum = 64;
  const size_t lead = learned ? 8 : 0;
  const size_t minimum = learned ? 16 : 8;
  if (generated.size() + lead < minimum || rows <= lead + 1 ||
      (learned && learned->size() < lead)) return false;
  uint32_t tail[maximum];
  const size_t size = std::min(maximum - lead, generated.size()) + lead;
  std::copy(generated.end() - (size - lead), generated.end(), tail);
  for (size_t i = 0; i < lead; ++i) tail[size - lead + i] = (*learned)[i].token;
  const std::vector<uint32_t> *best = nullptr;
  size_t next = 0, longest = minimum - 1;
  auto search = [&](const std::vector<uint32_t> &source, size_t end) {
    // An entire proposed block must already be available in the source.
    const size_t suffix = rows - 1 - lead;
    if (source.size() < suffix) return;
    end = std::min(end, source.size() - suffix);
    while (end > longest && longest < maximum) {
      const size_t last = end--;
      if (source[last - 1] != tail[size - 1]) continue;
      size_t length = 1;
      const size_t bound = std::min(size, last);
      while (length < bound && source[last - 1 - length] == tail[size - 1 - length])
        ++length;
      if (length > longest) { longest = length; best = &source; next = last; }
    }
  };
  search(generated, generated.size() - 1);
  search(prompt, prompt.size());
  if (!best) return false;
  out.clear();
  out.reserve(rows - 1);
  if (learned) out.insert(out.end(), learned->begin(), learned->begin() + lead);
  for (size_t i = next; i < next + rows - 1 - lead; ++i) {
    const uint32_t token = (*best)[i];
    out.push_back({token, {{token, 1.0}}});
  }
  return true;
}
