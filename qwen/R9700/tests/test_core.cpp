#include "light.h"
#include <assert.h>
#include <string.h>
int main(void) {
  light_memory m; light_row rows[LIGHT_MAX_ROWS]; uint64_t o = 0; uint32_t n = 0;
  memset(&m, 0, sizeof(m)); memset(rows, 0, sizeof(rows));
  m.arena[LIGHT_ARENA_WEIGHTS].capacity = 1024;
  assert(light_memory_reserve(&m, (light_arena_id)-1, 1, 1, &o) == LIGHT_ERR_ARGUMENT);
  assert(light_memory_reserve(&m, LIGHT_ARENA_WEIGHTS, 20, 256, &o) == LIGHT_OK && o == 0);
  assert(light_memory_reserve(&m, LIGHT_ARENA_WEIGHTS, 20, 256, &o) == LIGHT_OK && o == 256);
  assert(light_memory_reserve(&m, LIGHT_ARENA_WEIGHTS, 800, 1, &o) == LIGHT_ERR_NOMEM);
  m.dedicated = LIGHT_VRAM_COMMIT_LIMIT - 1;
  assert(light_memory_admit(&m, 2) == LIGHT_ERR_NOMEM);
  m.shared = 1; assert(light_memory_admit(&m, 0) == LIGHT_ERR_SAFETY);
  rows[3].active = 1; rows[3].request_id = 3; rows[7].active = 1; rows[7].request_id = 7; rows[7].cancelled = 1;
  assert(light_rows_compact(rows, &n) == LIGHT_OK && n == 1 && rows[0].request_id == 3 && rows[1].active == 0);
  return 0;
}
