#include "light_game_detector.h"
#include <cassert>

// CPU/Win32 only. No child process, Steam discovery, or GPU initialization.
int main() {
  wchar_t path[32768];
  const DWORD count = GetModuleFileNameW(nullptr, path, 32768);
  assert(count && count < 32768);
  std::wstring self(path, count);
  for (auto &ch : self) if (ch >= L'a' && ch <= L'z') ch -= L'a' - L'A';
  light_game_detector::options options;
  options.discover_steam = false;
  options.explicit_executables.push_back(self);
  light_game_detector detector(options);
  auto first = detector.scan();
  assert(detector.stats().snapshot_ok);
  assert(first.size() == 1 && first[0].app_id == 0);
  bool found = false;
  uint64_t creation = 0;
  for (const auto &process : first[0].processes) {
    if (process.pid != GetCurrentProcessId()) continue;
    found = true;
    assert(process.creation_time_100ns && !process.executable.empty() && !process.descendant);
    creation = process.creation_time_100ns;
  }
  assert(found);
  auto second = detector.scan();
  assert(second.size() == 1);
  found = false;
  for (const auto &process : second[0].processes)
    if (process.pid == GetCurrentProcessId()) { assert(process.creation_time_100ns == creation); found = true; }
  assert(found);
  options.excluded_executables.push_back(std::wstring(path, count));
  light_game_detector excluded(options);
  assert(excluded.scan().empty());
  light_game_detector::options empty;
  empty.discover_steam = false;
  light_game_detector no_matches(empty);
  assert(no_matches.scan().empty());
  return 0;
}
