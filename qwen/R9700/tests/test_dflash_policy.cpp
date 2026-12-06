#include "light_dflash_policy.h"
#include <cassert>
int main() {
  using namespace light;
  dflash_mode mode;
  assert(parse_dflash_mode("auto", mode) && mode == dflash_mode::automatic);
  assert(parse_dflash_mode("on", mode) && mode == dflash_mode::on);
  assert(parse_dflash_mode("off", mode) && mode == dflash_mode::off);
  assert(!parse_dflash_mode("invalid", mode));
  // Strict threshold, and no return to speculation on a partially decoded job.
  assert(next_dflash_enabled(dflash_mode::automatic, true, true, 4, 1));
  assert(!next_dflash_enabled(dflash_mode::automatic, true, true, 5, 1));
  assert(!next_dflash_enabled(dflash_mode::automatic, false, true, 0, 1));
  assert(!next_dflash_enabled(dflash_mode::automatic, false, true, 1, 0));
  assert(next_dflash_enabled(dflash_mode::automatic, false, true, 0, 0));
  assert(!next_dflash_enabled(dflash_mode::on, false, true, 0, 8));
  assert(next_dflash_enabled(dflash_mode::on, false, true, 5, 0));
  assert(next_dflash_enabled(dflash_mode::on, true, true, 100, 1));
  assert(!next_dflash_enabled(dflash_mode::off, true, true, 0, 1));
  assert(!next_dflash_enabled(dflash_mode::on, false, false, 0, 0));
  assert(dflash_admission_blocked(dflash_mode::on, false, true, 8));
  assert(dflash_admission_blocked(dflash_mode::automatic, true, true, 1));
  assert(!dflash_admission_blocked(dflash_mode::automatic, false, true, 1));
  assert(!dflash_admission_blocked(dflash_mode::off, false, true, 1));
  assert(!dflash_admission_blocked(dflash_mode::on, false, true, 0));
  assert(!dflash_admission_blocked(dflash_mode::automatic, true, true, 1, 2));
  assert(dflash_admission_blocked(dflash_mode::automatic, true, true, 2, 2));
  assert(dflash_admission_blocked(dflash_mode::on, false, true, 2, 2));
  assert(dflash_admission_blocked(dflash_mode::on, false, true, 1, 2));
  assert(!dflash_admission_blocked(dflash_mode::off, false, true, 8, 2));
}
