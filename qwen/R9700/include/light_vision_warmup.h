#ifndef LIGHT_VISION_WARMUP_H
#define LIGHT_VISION_WARMUP_H

#include "light_vision.h"
#include <limits.h>

typedef struct light_vision_warmup_shape {
  uint32_t width, height, visual_tokens;
} light_vision_warmup_shape;

/* Pure shape plan. Use a small padded area for non-factorable token limits.
 * These are normalized encoder inputs, so source-pixel limits guide aspect
 * ratios, not the maximum normalized area. CLIP requires each edge <= 46000.
 * Descending area primes the largest token-dependent storage first. */
static inline light_status light_vision_plan_warmup(
    const light_vision_limits *limits, uint32_t patch_size, uint32_t merge,
    light_vision_warmup_shape out[3], uint32_t *count) {
  if (!count) return LIGHT_ERR_ARGUMENT;
  *count = 0;
  if (!limits || !out || !patch_size || !merge || !limits->max_visual_tokens ||
      !limits->max_width || !limits->max_height ||
      limits->min_visual_tokens > limits->max_visual_tokens)
    return LIGHT_ERR_ARGUMENT;
  const uint64_t align = (uint64_t)patch_size * merge;
  if (align > 46000) return LIGHT_ERR_ARGUMENT;
  const uint64_t max_axis = 46000 / align;
  const uint64_t tokens = limits->max_visual_tokens;
  if (tokens > max_axis * max_axis) return LIGHT_ERR_ARGUMENT;
  uint64_t side = 1;
  while (side * side < tokens) ++side;
  uint64_t wide = limits->max_width / align;
  uint64_t tall = limits->max_height / align;
  if (wide < side) wide = side;
  if (tall < side) tall = side;
  if (wide > max_axis) wide = max_axis;
  if (tall > max_axis) tall = max_axis;
  if (wide > tokens) wide = tokens;
  if (tall > tokens) tall = tokens;
  const uint64_t widths[3] = {side, wide, (tokens + tall - 1) / tall};
  const uint64_t heights[3] = {(tokens + side - 1) / side, (tokens + wide - 1) / wide, tall};
  light_vision_warmup_shape next[3] = {};
  uint32_t n = 0;
  for (uint32_t i = 0; i < 3; ++i) {
    const uint64_t width = widths[i] * align, height = heights[i] * align;
    const uint64_t area = width * height, actual_tokens = widths[i] * heights[i];
    if (width > 46000 || height > 46000 || area > INT_MAX ||
        actual_tokens > UINT32_MAX) return LIGHT_ERR_ARGUMENT;
    uint32_t duplicate = 0;
    for (uint32_t j = 0; j < n; ++j)
      duplicate |= next[j].width == width && next[j].height == height;
    if (!duplicate) next[n++] = {(uint32_t)width, (uint32_t)height, (uint32_t)actual_tokens};
  }
  for (uint32_t i = 0; i < n; ++i)
    for (uint32_t j = i + 1; j < n; ++j)
      if (next[j].visual_tokens > next[i].visual_tokens) {
        const light_vision_warmup_shape swap = next[i]; next[i] = next[j]; next[j] = swap;
      }
  for (uint32_t i = 0; i < n; ++i) out[i] = next[i];
  *count = n;
  return LIGHT_OK;
}
#endif
