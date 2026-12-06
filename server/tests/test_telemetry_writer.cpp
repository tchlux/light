#include "light_telemetry.h"
#include <algorithm>
#include <cassert>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <thread>

int main() {
  const auto dir = std::filesystem::temp_directory_path() / "light-telemetry-writer-test";
  std::error_code ignored;
  std::filesystem::remove_all(dir, ignored);
  light_telemetry_config c{};
  c.directory = dir.string(); c.queue_events = 512; c.rotate_bytes = 2048;
  c.rotate_ns = 0; c.flush_ms = 5; c.retention_files = 100; c.compress_rotated = true;
  light_telemetry writer;
  assert(writer.start(c, "test-fingerprint"));
  for (uint64_t i = 1; i <= 100; ++i)
    writer.emit("test_event", i, {{"index", i}, {"payload", std::string(64, 'x')}}, i == 100);
  writer.stop();
  const light_telemetry_stats stats = writer.stats();
  assert(stats.enqueued == 102 && stats.written == 102 && stats.dropped == 0);
  assert(stats.rotations > 0 && stats.disk_errors == 0);
#if defined(_WIN32)
  assert(stats.compression_ns > 0 && stats.compression_errors == 0);
#endif
  uint64_t lines = 0;
  std::vector<uint64_t> sequences;
  for (const auto &entry : std::filesystem::directory_iterator(dir)) {
    std::ifstream input(entry.path()); std::string line;
    while (std::getline(input, line)) {
      const auto event = nlohmann::json::parse(line);
      assert(event["schema_version"] == "1.0.0");
      sequences.push_back(event["sequence"]); ++lines;
    }
  }
  assert(lines == 102);
  std::sort(sequences.begin(), sequences.end());
  for (uint64_t i = 0; i < sequences.size(); ++i) assert(sequences[i] == i + 1u);
  std::filesystem::remove_all(dir, ignored);

  light_telemetry_config pressure_config{};
  pressure_config.directory = dir.string(); pressure_config.queue_events = 1;
  pressure_config.rotate_bytes = 0; pressure_config.rotate_ns = 0;
  light_telemetry pressure;
  assert(pressure.start(pressure_config, "pressure"));
  const std::string large(256u, 'p');
  std::vector<std::thread> producers;
  for (uint64_t thread = 0; thread < 8u; ++thread)
    producers.emplace_back([&, thread] {
      for (uint64_t i = 0; i < 2000u; ++i)
        pressure.emit("pressure", thread * 2000u + i + 1u, {{"payload", large}});
    });
  for (auto &producer : producers) producer.join();
  pressure.stop();
  assert(pressure.stats().dropped > 0 && pressure.stats().disk_errors == 0);
  std::filesystem::remove_all(dir, ignored);

  const auto invalid = std::filesystem::temp_directory_path() / "light-telemetry-not-a-directory";
  { std::ofstream marker(invalid); marker << "file"; }
  light_telemetry_config bad_config{}; bad_config.directory = invalid.string();
  light_telemetry bad;
  assert(!bad.start(bad_config, "disk-error") && bad.stats().disk_errors > 0);
  std::filesystem::remove(invalid, ignored);
  return 0;
}
