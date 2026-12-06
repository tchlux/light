#pragma once
#include "json.hpp"
#include <optional>
#include <string>
#include <windows.h>

// Inspect the spooled upload while its delete-on-close handle is live. Discard
// nested values.
enum class light_model_name { invalid, omitted, unknown, qwen, inkling };
inline light_model_name read_model_name(HANDLE file, size_t length) {
  if (!length)
    return light_model_name::invalid;
  HANDLE mapping =
      CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!mapping)
    return light_model_name::invalid;
  auto bytes =
      static_cast<const char *>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
  struct view_guard {
    HANDLE handle;
    const char *view;
    ~view_guard() {
      if (view)
        UnmapViewOfFile(view);
      CloseHandle(handle);
    }
  } guard{mapping, bytes};
  if (!bytes)
    return light_model_name::invalid;
  struct model_reader : nlohmann::detail::json_sax_acceptor<nlohmann::json> {
    int depth = 0;
    bool wanted = false, object = false;
    light_model_name model = light_model_name::omitted;
    bool start_object(size_t) {
      if (!depth)
        object = true;
      ++depth;
      return true;
    }
    bool end_object() {
      --depth;
      return true;
    }
    bool start_array(size_t) {
      ++depth;
      return true;
    }
    bool end_array() {
      --depth;
      return true;
    }
    bool key(std::string &s) {
      wanted = depth == 1 && s == "model";
      if (wanted) {
        if (model != light_model_name::omitted)
          return false;
        model = light_model_name::invalid;
      }
      return true;
    }
    bool string(std::string &s) {
      if (depth == 1 && wanted) {
        model = s == "Qwen3.8-27B" ? light_model_name::qwen
                : (s == "inkling-mini" || s == "Inkling-2-Mini" ||
                   s == "inkling-2-mini")
                    ? light_model_name::inkling
                    : light_model_name::unknown;
        wanted = false;
      }
      return true;
    }
  } reader;
  if (!nlohmann::json::sax_parse(bytes, bytes + length, &reader))
    return light_model_name::invalid;
  return reader.object ? reader.model : light_model_name::invalid;
}
