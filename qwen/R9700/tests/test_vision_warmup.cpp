#include "light_vision_warmup.h"
#include <assert.h>
#include <stdint.h>

int main() {
  light_vision_limits limits{8192, 8192, 33554432, 1024, 4096, 4};
  light_vision_warmup_shape shapes[3]{};
  uint32_t count = 0;
  assert(light_vision_plan_warmup(&limits, 16, 2, shapes, &count) == LIGHT_OK);
  assert(count == 3 && shapes[0].width == 2048 && shapes[0].height == 2048);
  assert(shapes[1].width == 8192 && shapes[1].height == 512);
  assert(shapes[2].width == 512 && shapes[2].height == 8192);
  for (uint32_t cap = 1; cap <= 8192; ++cap) {
    limits.min_visual_tokens = 1;
    limits.max_visual_tokens = cap;
    assert(light_vision_plan_warmup(&limits, 16, 2, shapes, &count) == LIGHT_OK);
    assert(count >= 1 && count <= 3);
    for (uint32_t i = 0; i < count; ++i) {
      assert(shapes[i].width && shapes[i].height);
      assert(shapes[i].width % 32 == 0 && shapes[i].height % 32 == 0);
      assert(shapes[i].width <= 46000 && shapes[i].height <= 46000);
      assert(shapes[i].visual_tokens >= cap && shapes[i].visual_tokens - cap < 256);
      assert((uint64_t)shapes[i].width * shapes[i].height / 1024 == shapes[i].visual_tokens);
      if (i) assert(shapes[i - 1].visual_tokens >= shapes[i].visual_tokens);
      for (uint32_t j = 0; j < i; ++j)
        assert(shapes[i].width != shapes[j].width || shapes[i].height != shapes[j].height);
    }
  }
  limits.max_width = limits.max_height = 32;
  limits.max_visual_tokens = 4096;
  assert(light_vision_plan_warmup(&limits, 16, 2, shapes, &count) == LIGHT_OK && count == 1);
  limits.max_visual_tokens = UINT32_MAX;
  assert(light_vision_plan_warmup(&limits, 16, 2, shapes, &count) == LIGHT_ERR_ARGUMENT && count == 0);
  limits.max_visual_tokens = 4096;
  assert(light_vision_plan_warmup(&limits, UINT32_MAX, UINT32_MAX, shapes, &count) == LIGHT_ERR_ARGUMENT);
  assert(light_vision_plan_warmup(&limits, 0, 2, shapes, &count) == LIGHT_ERR_ARGUMENT);
  assert(light_vision_plan_warmup(nullptr, 16, 2, shapes, &count) == LIGHT_ERR_ARGUMENT);
  return 0;
}
