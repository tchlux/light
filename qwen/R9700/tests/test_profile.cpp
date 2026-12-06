#include "light_profile.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static FILE *open_file(const char *path, const char *mode) {
#ifdef _WIN32
  FILE *file = nullptr;
  return fopen_s(&file, path, mode) == 0 ? file : nullptr;
#else
  return fopen(path, mode);
#endif
}
static light_profile_event make(uint64_t seq, uint64_t ns,
                                light_profile_phase phase) {
  light_profile_event e;
  memset(&e, 0, sizeof(e));
  e.request_id = 7;
  e.sequence = seq;
  e.duration_ns = ns;
  e.phase = phase;
  e.role = LIGHT_PROFILE_ROLE_ATTN;
  e.input_tokens = 1;
  e.context_tokens = 1;
  e.grid_x = e.grid_y = e.grid_z = e.block_x = e.block_y = e.block_z = 1;
  assert(light_profile_label_set(&e.op, "op", 2) == LIGHT_OK);
  assert(light_profile_label_set(&e.tensor, "tensor", 6) == LIGHT_OK);
  assert(light_profile_label_set(&e.quant, "q8", 2) == LIGHT_OK);
  assert(light_profile_label_set(&e.kernel, "kernel", 6) == LIGHT_OK);
  return e;
}
static void test_percentile(void) {
  light_profile_event events[300];
  light_profile p;
  light_profile_group groups[2];
  uint64_t scratch[300];
  uint32_t n, i;
  const light_profile_validity *v;
  assert(light_profile_init(&p, events, 300, 7, 300) == LIGHT_OK);
  for (i = 0; i < 300; i++) {
    light_profile_event e =
        make(i, i + 1, (i & 1) ? LIGHT_PROFILE_DECODE : LIGHT_PROFILE_PREFILL);
    assert(light_profile_record(&p, &e) == LIGHT_OK);
  }
  assert(light_profile_finalize(&p, &v) == LIGHT_OK && v->valid);
  assert(light_profile_aggregate(&p, groups, 2, &n, scratch, 300) == LIGHT_OK &&
         n == 2);
  assert((groups[0].p50_ns == 150 && groups[0].p95_ns == 286) ||
         (groups[1].p50_ns == 150 && groups[1].p95_ns == 286));
  assert(light_profile_aggregate(&p, groups, 1, &n, scratch, 300) ==
         LIGHT_ERR_NOMEM);
  assert(light_profile_aggregate(&p, groups, 2, &n, scratch, 299) ==
         LIGHT_ERR_ARGUMENT);
}
static void test_validity(void) {
  light_profile_event events[2];
  light_profile p;
  const light_profile_validity *v;
  light_profile_event e = make(0, 1, LIGHT_PROFILE_PREFILL);
  assert(light_profile_init(&p, events, 2, 7, 1) == LIGHT_OK);
  assert(light_profile_record(&p, &e) == LIGHT_OK);
  e.sequence = 1;
  assert(light_profile_record(&p, &e) == LIGHT_OK);
  assert(light_profile_finalize(&p, &v) == LIGHT_ERR_STATE && !v->valid &&
         v->recorded == 2);
  assert(light_profile_init(&p, events, 2, 7, 2) == LIGHT_OK);
  e = make(1, 1, LIGHT_PROFILE_PREFILL);
  assert(light_profile_record(&p, &e) == LIGHT_ERR_STATE);
  assert(light_profile_finalize(&p, &v) == LIGHT_ERR_STATE &&
         v->sequence_error == 1);
  assert(light_profile_init(&p, events, 1, 7, 1) == LIGHT_OK);
  e = make(0, 1, LIGHT_PROFILE_PREFILL);
  e.op.data[2] = 'x';
  assert(light_profile_record(&p, &e) == LIGHT_ERR_ARGUMENT);
  assert(light_profile_finalize(&p, &v) == LIGHT_ERR_STATE &&
         v->malformed == 1);
}
static void test_serial(void) {
  light_profile_event events[1];
  light_profile p;
  const light_profile_validity *v;
  light_profile_event e = make(0, 1, LIGHT_PROFILE_PREFILL);
  FILE *f;
  char line[512];
  unsigned rows = 0, terms = 0;
  assert(light_profile_init(&p, events, 1, 7, 1) == LIGHT_OK);
  assert(light_profile_record(&p, &e) == LIGHT_OK);
  assert(light_profile_finalize(&p, &v) == LIGHT_OK);
  f = open_file("light_profile_test.jsonl", "wb");
  assert(f && light_profile_write_jsonl(&p, f) == LIGHT_OK);
  fclose(f);
  assert(light_profile_write_jsonl(&p, f) == LIGHT_ERR_STATE);
  f = open_file("light_profile_test.jsonl", "rb");
  assert(f);
  while (fgets(line, sizeof(line), f)) {
    rows++;
    if (strstr(line, "validity"))
      terms++;
  }
  fclose(f);
  remove("light_profile_test.jsonl");
  assert(rows == 2 && terms == 1);
  assert(light_profile_record(&p, &e) == LIGHT_ERR_STATE);
  assert(light_profile_write_jsonl(&p, stdout) == LIGHT_ERR_STATE);
}
static void test_adversarial(void) {
  light_profile_event events[2];
  light_profile p;
  light_profile_event e = make(0, 1, LIGHT_PROFILE_PREFILL), bad;
  light_profile_group groups[2];
  uint64_t scratch[2];
  uint32_t n;
  const light_profile_validity *v;
  assert(light_profile_init(&p, events, 1, 7, 1) == LIGHT_OK);
  assert(light_profile_record(&p, &e) == LIGHT_OK);
  bad = make(1, 1, LIGHT_PROFILE_PREFILL);
  bad.op.length = 48;
  assert(light_profile_record(&p, &bad) == LIGHT_ERR_ARGUMENT);
  assert(light_profile_finalize(&p, &v) == LIGHT_ERR_STATE &&
         v->malformed == 1);
  assert(light_profile_init(&p, events, 2, 7, 2) == LIGHT_OK);
  assert(light_profile_record(&p, &e) == LIGHT_OK);
  e.sequence = 1;
  assert(light_profile_record(&p, &e) == LIGHT_OK);
  assert(light_profile_finalize(&p, &v) == LIGHT_OK);
  assert(light_profile_aggregate(&p, (light_profile_group *)events, 2, &n,
                                 scratch, 2) == LIGHT_ERR_SAFETY);
  assert(light_profile_aggregate(&p, groups, 2, &n, (uint64_t *)groups, 2) ==
         LIGHT_ERR_SAFETY);
}
int main(void) {
  light_profile_label z;
  assert(light_profile_label_set(&z, "bad quote", 9) == LIGHT_ERR_ARGUMENT);
  assert(light_profile_label_set(&z, "bad\\slash", 9) == LIGHT_ERR_ARGUMENT);
  test_percentile();
  test_validity();
  test_serial();
  test_adversarial();
  return 0;
}
