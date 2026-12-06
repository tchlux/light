#ifndef LIGHT_TOOL_PROTOCOL_H
#define LIGHT_TOOL_PROTOCOL_H

#include "openai_chat.h"
#include <atomic>

namespace light_tool_protocol {
using json = light_openai::json;

enum class output_kind { none, valid, malformed };
inline std::atomic<uint64_t> output_call_sequence{0};

inline output_kind parse_output(
    const std::string &text, const std::vector<light_openai::tool_definition> &tools,
    bool parallel_tool_calls, json &calls, std::string &content,
    std::string &error) {
  const size_t first = text.find("<tool_call>");
  const bool has_marker = first != std::string::npos ||
                          text.find("<function=") != std::string::npos ||
                          text.find("</tool_call>") != std::string::npos;
  if (!has_marker) { content = text; return output_kind::none; }
  if (first == std::string::npos) {
    error = "tool markup is missing <tool_call>";
    return output_kind::malformed;
  }
  content = light_openai::trim(text.substr(0, first));
  calls = json::array();
  size_t at = first;
  while (true) {
    while (at < text.size() && std::isspace((unsigned char)text[at])) ++at;
    if (text.compare(at, 11u, "<tool_call>") != 0) {
      error = "tool call must start with <tool_call>";
      return output_kind::malformed;
    }
    at += 11u;
    while (at < text.size() && std::isspace((unsigned char)text[at])) ++at;
    if (text.compare(at, 10u, "<function=") != 0) {
      error = "tool call is missing its function name";
      return output_kind::malformed;
    }
    at += 10u;
    const size_t name_end = text.find('>', at);
    if (name_end == std::string::npos || name_end == at) {
      error = "tool function tag is incomplete";
      return output_kind::malformed;
    }
    const std::string name = text.substr(at, name_end - at);
    const auto *definition = light_openai::find_tool(tools, name);
    if (!definition) {
      error = "unknown tool: " + name;
      return output_kind::malformed;
    }
    at = name_end + 1u;
    json arguments = json::object();
    while (true) {
      while (at < text.size() && std::isspace((unsigned char)text[at])) ++at;
      if (text.compare(at, 11u, "</function>") == 0) {
      at += 11u;
      break;
      }
      if (text.compare(at, 11u, "<parameter=") != 0) {
        error = "tool function contains text outside a parameter";
        return output_kind::malformed;
      }
      at += 11u;
      const size_t key_end = text.find('>', at);
      if (key_end == std::string::npos || key_end == at) {
        error = "tool parameter tag is incomplete";
        return output_kind::malformed;
      }
      const std::string key = text.substr(at, key_end - at);
      if (arguments.contains(key)) {
        error = "tool parameter is repeated: " + key;
        return output_kind::malformed;
      }
      const size_t value_begin = key_end + 1u;
      const size_t value_end = text.find("</parameter>", value_begin);
      if (value_end == std::string::npos) {
        error = "tool parameter is missing </parameter>";
        return output_kind::malformed;
      }
      std::string value = text.substr(value_begin, value_end - value_begin);
      if (!value.empty() && value.front() == '\n') value.erase(value.begin());
      if (!value.empty() && value.back() == '\n') value.pop_back();
      const json *schema = nullptr;
      if (definition->parameters.is_object() &&
          definition->parameters.contains("properties") &&
          definition->parameters["properties"].is_object() &&
          definition->parameters["properties"].contains(key))
        schema = &definition->parameters["properties"][key];
      const bool string_value = schema && schema->is_object() &&
                                schema->value("type", "") == "string";
      if (string_value) arguments[key] = value;
      else {
        try { arguments[key] = json::parse(light_openai::trim(value)); }
        catch (...) { arguments[key] = value; }
      }
      at = value_end + 12u;
    }
    while (at < text.size() && std::isspace((unsigned char)text[at])) ++at;
    if (text.compare(at, 12u, "</tool_call>") != 0) {
      error = "tool call is missing </tool_call>";
      return output_kind::malformed;
    }
    at += 12u;
    try {
      light_openai::validate_schema(arguments, definition->parameters, "tool.arguments");
    } catch (const light_openai::api_error &e) {
      error = e.what();
      return output_kind::malformed;
    }
    calls.push_back({{"id", "call_" + std::to_string(++output_call_sequence)},
                     {"type", "function"},
                     {"function", {{"name", name}, {"arguments", arguments.dump()}}}});
    if (!parallel_tool_calls && calls.size() > 1u) {
      error = "parallel tool calls are disabled";
      return output_kind::malformed;
    }
    while (at < text.size() && std::isspace((unsigned char)text[at])) ++at;
    if (at == text.size()) break;
    if (text.compare(at, 11u, "<tool_call>") != 0) {
      error = "text after a tool call is not allowed";
      return output_kind::malformed;
    }
  }
  if (calls.empty()) {
    error = "tool markup did not contain a call";
    return output_kind::malformed;
  }
  return output_kind::valid;
}
} // namespace light_tool_protocol

#endif
