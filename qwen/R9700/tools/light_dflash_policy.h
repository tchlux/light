#ifndef LIGHT_DFLASH_POLICY_H
#define LIGHT_DFLASH_POLICY_H
#include <cstdint>
#include <string_view>

namespace light {
enum class dflash_mode { automatic, on, off };
inline const char *dflash_mode_name(dflash_mode mode) {
  return mode == dflash_mode::automatic ? "auto" : mode == dflash_mode::on ? "on" : "off";
}
inline bool parse_dflash_mode(std::string_view text, dflash_mode &mode) {
  if (text == "auto") mode = dflash_mode::automatic;
  else if (text == "on") mode = dflash_mode::on;
  else if (text == "off") mode = dflash_mode::off;
  else return false;
  return true;
}
// Called only between executor operations. Enabling requires a fresh request:
// a draft cache cannot follow tokens produced by ordinary decoding.
inline bool next_dflash_enabled(dflash_mode mode, bool enabled, bool loaded,
                                uint32_t queued, uint32_t admitted) {
  if (!loaded || mode == dflash_mode::off) return false;
  if (mode == dflash_mode::on) return enabled || admitted == 0;
  if (enabled) return queued <= 4;
  return admitted == 0 && queued == 0;
}
inline bool dflash_admission_blocked(dflash_mode mode, bool enabled,
                                     bool loaded, uint32_t admitted,
                                     uint32_t concurrency = 1) {
  if (!loaded) return false;
  if (mode == dflash_mode::on && !enabled) return admitted != 0;
  return enabled && admitted >= concurrency;
}
} // namespace light
#endif
