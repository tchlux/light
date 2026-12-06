// Isolated external-pressure test helper. Never launch against a live service.
// Usage: hold_gpu_memory MiB seconds (1..4096 MiB, 1..180 seconds).
// Ordinary C++17; link amdhip64 and use the bundled HIP include directory.
#include <hip/hip_runtime.h>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace {
bool bounded_number(const char *text, uint32_t maximum, uint32_t &value) {
  if (!text || !*text) return false;
  const char *end = text + std::strlen(text);
  for (const char *at = text; at != end; ++at)
    if (*at < '0' || *at > '9') return false;
  const auto result = std::from_chars(text, end, value);
  return result.ec == std::errc{} && result.ptr == end && value && value <= maximum;
}
std::string quoted(const char *text) {
  static constexpr char hex[] = "0123456789abcdef";
  std::string result = "\"";
  for (const unsigned char *at = reinterpret_cast<const unsigned char *>(text); *at; ++at) {
    if (*at == '"' || *at == '\\') { result += '\\'; result += static_cast<char>(*at); }
    else if (*at < 0x20u) {
      result += "\\u00"; result += hex[*at >> 4]; result += hex[*at & 15u];
    } else result += static_cast<char>(*at);
  }
  result += '"';
  return result;
}
int error(const char *operation, const char *message, void *allocation = nullptr) {
  std::fprintf(stderr, "{\"event\":\"error\",\"operation\":%s,\"message\":%s}\n",
               quoted(operation).c_str(), quoted(message).c_str());
  if (allocation) {
    const hipError_t released = hipFree(allocation);
    if (released != hipSuccess)
      std::fprintf(stderr, "{\"event\":\"error\",\"operation\":\"cleanup_hipFree\",\"message\":%s}\n",
                   quoted(hipGetErrorString(released)).c_str());
  }
  std::fflush(stderr);
  return 1;
}
}

int main(int argc, char **argv) {
  uint32_t mib = 0u, seconds = 0u;
  if (argc != 3 || !bounded_number(argv[1], 4096u, mib) ||
      !bounded_number(argv[2], 180u, seconds))
    return error("arguments", "usage: hold_gpu_memory MiB seconds; unsigned decimal only, MiB 1..4096, seconds 1..180");
  const uint64_t bytes = static_cast<uint64_t>(mib) * 1024u * 1024u;
  if (bytes > SIZE_MAX) return error("arguments", "requested bytes exceed host address size");
  hipError_t status = hipSetDevice(0);
  if (status != hipSuccess) return error("hipSetDevice", hipGetErrorString(status));
  hipDeviceProp_t properties{};
  status = hipGetDeviceProperties(&properties, 0);
  if (status != hipSuccess) return error("hipGetDeviceProperties", hipGetErrorString(status));
  void *allocation = nullptr;
  status = hipMalloc(&allocation, static_cast<size_t>(bytes));
  if (status != hipSuccess) return error("hipMalloc", hipGetErrorString(status));
  status = hipMemset(allocation, 0xa5, static_cast<size_t>(bytes));
  if (status != hipSuccess) return error("hipMemset", hipGetErrorString(status), allocation);
  status = hipDeviceSynchronize();
  if (status != hipSuccess) return error("hipDeviceSynchronize", hipGetErrorString(status), allocation);
#if defined(_WIN32)
  const unsigned long pid = GetCurrentProcessId();
#else
  const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
  const int written = std::printf(
      "{\"event\":\"ready\",\"pid\":%lu,\"bytes\":%llu,\"seconds\":%u,\"device\":0,\"name\":%s,\"architecture\":%s}\n",
      pid, static_cast<unsigned long long>(bytes), seconds,
      quoted(properties.name).c_str(), quoted(properties.gcnArchName).c_str());
  if (written < 0 || std::fflush(stdout) != 0)
    return error("ready_output", "could not publish readiness", allocation);
  std::this_thread::sleep_for(std::chrono::seconds(seconds));
  status = hipFree(allocation);
  if (status != hipSuccess) return error("hipFree", hipGetErrorString(status));
  if (std::printf("{\"event\":\"released\",\"pid\":%lu,\"bytes\":%llu}\n",
                  pid, static_cast<unsigned long long>(bytes)) < 0 || std::fflush(stdout) != 0)
    return error("released_output", "could not publish release confirmation");
  return 0;
}
