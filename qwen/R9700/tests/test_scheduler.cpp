#include "light_scheduler.h"
#include <cassert>
int main() {
  light_scheduler_config c{100u, 2u};
  light_decode_plan p{};
  light_schedule_candidate q[8]{};
  for (uint32_t i = 0; i < 8; i++) {
    q[i].request_id = i + 1;
    q[i].ready_ns = 1000;
    q[i].active = 1;
    q[i].reservation_tokens = 256;
  }
  assert(light_scheduler_decode_plan(&c, q, 8, 1000, &p) == LIGHT_OK &&
         p.physical_width == 8 && p.active_mask == 255u);
  assert(light_scheduler_decode_plan(&c, q, 7, 1050, &p) == LIGHT_OK &&
         p.deferred);
  assert(light_scheduler_decode_plan(&c, q, 7, 1100, &p) == LIGHT_OK &&
         p.physical_width == 8 && p.active_count == 7 && p.active_mask == 127u);
  assert(light_scheduler_decode_plan(&c, q, 3, 1100, &p) == LIGHT_OK &&
         p.physical_width == 4 && p.active_mask == 7u);
  assert(light_scheduler_decode_plan(&c, q, 2, 1100, &p) == LIGHT_OK &&
         p.physical_width == 2 && p.active_count == 2 && p.active_mask == 3u);
  assert(light_scheduler_decode_plan(&c, q, 2, 1050, &p) == LIGHT_OK &&
         p.deferred);
  q[0].latency_sensitive = 1;
  assert(light_scheduler_decode_plan(&c, q, 1, 1000, &p) == LIGHT_OK &&
         p.physical_width == 1);
  q[0].reservation_tokens = 1024;
  q[1].reservation_tokens = 256;
  q[0].bypass_count = 0;
  uint32_t pick = 99;
  assert(light_scheduler_admission_pick(&c, q, 2, 256, &pick) == LIGHT_OK &&
         pick == 1 && q[0].bypass_count == 1);
  assert(light_scheduler_admission_pick(&c, q, 2, 256, &pick) == LIGHT_OK &&
         pick == 1 && q[0].bypass_count == 2);
  assert(light_scheduler_admission_pick(&c, q, 2, 256, &pick) == LIGHT_OK &&
         pick == UINT32_MAX);
}
