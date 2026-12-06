#include "light_gguf.h"
#include <cstdio>
#include <cstring>
#include <cstdint>

static void u32(unsigned char *&p, uint32_t v) { memcpy(p, &v, 4); p += 4; }
static void u64(unsigned char *&p, uint64_t v) { memcpy(p, &v, 8); p += 8; }

static int one(uint32_t type, uint64_t elems, uint64_t want) {
  unsigned char buffer[512];
  unsigned char *p = buffer;
  const size_t data_offset = 64u;
  light_gguf_inventory inventory;
  const light_gguf_tensor *tensor;
  memset(buffer, 0, sizeof(buffer));
  u32(p, 0x46554747u);
  u32(p, 3u);
  u64(p, 1u);
  u64(p, 0u);
  u64(p, 1u);
  *p++ = 'x';
  u32(p, 1u);
  u64(p, elems);
  u32(p, type);
  u64(p, 0u);
  if (light_gguf_inventory_init(&inventory) != LIGHT_OK) return 0;
  if (light_gguf_inventory_parse(&inventory, buffer, data_offset,
                                 data_offset + want, 0) != LIGHT_OK) {
    light_gguf_inventory_free(&inventory);
    light_gguf_inventory_free(&inventory);
    return 0;
  }
  tensor = light_gguf_find(&inventory, "x");
  if (!tensor || tensor->byte_size != want || tensor->byte_offset != data_offset) {

    light_gguf_inventory_free(&inventory);
    return 0;
  }
  light_gguf_inventory_free(&inventory);
  return 1;
}

int main(void) {
  struct Case { uint32_t type; uint64_t elements; uint64_t bytes; };
  const Case cases[] = {{15u, 256u, 292u}, {16u, 256u, 66u},
                        {17u, 256u, 74u},  {18u, 256u, 98u},
                        {19u, 256u, 50u},  {20u, 32u, 18u},
                        {21u, 256u, 110u}, {22u, 256u, 82u},
                        {23u, 256u, 136u}, {24u, 1u, 1u},
                        {25u, 1u, 2u},     {26u, 1u, 4u},
                        {27u, 1u, 8u}};
  uint32_t i;
  for (i = 0u; i < sizeof(cases) / sizeof(cases[0]); ++i)
    if (!one(cases[i].type, cases[i].elements, cases[i].bytes)) {
      std::fprintf(stderr, "type-size failure type=%u\n", cases[i].type);
      return 1;
    }
  std::puts("light_gguf_type_sizes=pass");
  return 0;
}