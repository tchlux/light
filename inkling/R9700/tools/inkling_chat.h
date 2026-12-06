#pragma once
#include "json.hpp"
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
using json = nlohmann::json;
namespace inkling {
inline void require(bool ok, const std::string &message) {
  if (!ok)
    throw std::invalid_argument(message);
}
inline std::string text(const json &v) {
  require(v.is_string(), "Expected text");
  std::string s = v.get<std::string>();
  require(s.find("<|") == std::string::npos,
          "Reserved control token in message");
  return s;
}
inline std::string effort(const json &value) {
  static const std::map<std::string, std::string> levels = {
      {"none", "0"},   {"minimal", "0.1"}, {"low", "0.2"}, {"medium", "0.7"},
      {"high", "0.9"}, {"xhigh", "0.99"},  {"max", "0.99"}};
  if (value.is_number()) {
    double n = value.get<double>();
    require(std::isfinite(n) && n >= 0 && n <= .99,
            "Effort must be between 0 and 0.99");
    return n == 0 ? "0" : value.dump();
  }
  auto it = levels.find(value.get<std::string>());
  require(it != levels.end(), "Unknown reasoning effort");
  return it->second;
}
inline constexpr char image_placeholder[] = "<|unused_200054|>";
inline std::string render(const json &body, bool *starts_in_answer = nullptr, bool *mask_thinking = nullptr,
                          std::vector<std::string> *images = nullptr) {
  const auto &messages = body.at("messages");
  require(messages.is_array() && !messages.empty() && messages.size() <= 1024,
          "Expected 1 to 1024 messages");
  auto kwargs = body.value("chat_template_kwargs", json::object());
  require(kwargs.is_object(), "Expected chat_template_kwargs object");
  json level = "high";
  bool specified = false, no_reasoning = false;
  auto set_effort = [&](const json &v) {
    const auto normalized = effort(v);
    require(!specified || normalized == effort(level), "Conflicting effort settings");
    specified = true;
    no_reasoning |= v == "none";
    level = v;
  };
  if (body.contains("reasoning_effort")) set_effort(body.at("reasoning_effort"));
  if (kwargs.contains("reasoning_effort")) set_effort(kwargs.at("reasoning_effort"));
  if (body.contains("reasoning")) {
    const auto &r = body.at("reasoning");
    if (r.is_string()) set_effort(r);
    else {
      require(r.is_object() && r.contains("effort"), "Expected reasoning.effort");
      set_effort(r.at("effort"));
    }
  }
  if (kwargs.contains("enable_thinking")) {
    require(kwargs["enable_thinking"].is_boolean(),
            "enable_thinking must be boolean");
    if (!kwargs["enable_thinking"].get<bool>() &&
        !specified)
      level = "none";
  }
  const std::string effort_header =
      "<|message_system|><|content_text|>Thinking effort level: " +
      effort(level) + "<|end_message|>";
  const auto choice = body.value("tool_choice", std::string("auto"));
  require(choice == "auto" || choice == "none", "Unsupported tool_choice");
  const bool active_tools = body.contains("tools") && !body["tools"].empty() && choice != "none";
  const bool disable_thinking = no_reasoning || !kwargs.value("enable_thinking", true);
  const bool direct = disable_thinking && !active_tools;
  if (mask_thinking) *mask_thinking = disable_thinking && active_tools;
  if (starts_in_answer) *starts_in_answer = direct;
  bool emitted = false;
  std::map<std::string, std::string> tools;
  std::string out;
  size_t image_count = 0;
  if (active_tools) {
    json specs = json::array();
    for (const auto &tool : body.at("tools")) {
      const auto &fn = tool.at("function");
      specs.push_back({{"type", "function"},
                       {"name", text(fn.at("name"))},
                       {"description", fn.value("description", "")},
                       {"parameters", fn.value("parameters", json::object())}});
    }
    out = "<|message_system|>tool_declare<|content_xml|>" + text(specs.dump()) +
          "<|end_message|>";
  }
  for (const auto &m : messages) {
    auto role = m.at("role").get<std::string>();
    if (role == "developer")
      role = "system";
    require(role == "assistant" || role == "system" || role == "user" ||
                role == "tool",
            "Unknown message role");
    if (role != "system" && !emitted) {
      out += effort_header;
      emitted = true;
    }
    std::string head =
        "<|message_" + (role == "assistant" ? "model" : role) + "|>";
    if ((role == "tool" || role == "assistant") && m.contains("name"))
      head += text(m["name"]);
    else if (role == "tool" && m.contains("tool_call_id")) {
      auto it = tools.find(m.at("tool_call_id").get<std::string>());
      require(it != tools.end(), "Unknown tool_call_id");
      head += it->second;
    }
    auto put = [&](const char *kind, const json &s) {
      out += head + kind + text(s) + "<|end_message|>";
    };
    bool thinking = role == "assistant" && m.contains("reasoning_content") &&
                    m["reasoning_content"].is_string() &&
                    m["reasoning_content"] != "";
    if (thinking)
      put("<|content_thinking|>", m["reasoning_content"]);
    const auto &c = m.value("content", json(nullptr));
    if (c.is_string() && (c != "" || !(thinking || m.contains("tool_calls"))))
      put("<|content_text|>", c);
    else if (c.is_array())
      for (const auto &part : c) {
        if (part.is_string())
          put("<|content_text|>", part);
        else {
          auto type = part.value("type", std::string("text"));
          if (type == "image_url" || type == "input_image" || type == "image") {
            require(role == "user" || role == "tool", "Images require a user or tool message");
            const auto &image = part.at("image_url");
            if (image.is_object()) {
              for (const auto &field : image.items())
                require(field.key() == "url" || field.key() == "detail", "Unsupported image_url field");
              require(image.value("detail", std::string("auto")) == "auto", "Only image detail auto is supported");
            }
            require(part.value("detail", std::string("auto")) == "auto", "Only image detail auto is supported");
            const auto &url = image.is_object() ? image.at("url") : image;
            require(url.is_string() && (type != "image_url" || image.is_object()), "Expected image_url.url");
            require(++image_count <= 4, "At most four images per request");
            if (images) images->push_back(url.get<std::string>());
            out += head + "<|content_image|>" + image_placeholder + "<|end_message|>";
            continue;
          }
          require(type == "text" || type == "input_text",
                  "Unsupported Inkling content part");
          put("<|content_text|>", part.at("text"));
        }
      }
    else
      require(c.is_null() || c.is_string(), "Invalid message content");
    if (role == "assistant") {
      for (const auto &call : m.value("tool_calls", json::array())) {
        const auto &fn = call.at("function");
        auto name = text(fn.at("name"));
        auto args = fn.at("arguments");
        if (args.is_string())
          args = json::parse(args.get<std::string>());
        require(args.is_object(), "Expected tool arguments object");
        out += "<|message_model|>" + name +
               "<|content_invoke_tool_json|>{\"name\":" + json(name).dump() +
               ",\"args\":" + text(args.dump()) + "}<|end_message|>";
        if (call.contains("id"))
          tools[call.at("id").get<std::string>()] = name;
      }
      out += "<|content_model_end_sampling|>";
    }
  }
  if (!emitted)
    out += effort_header;
  if (disable_thinking) out += "<|message_model|>";
  if (direct) out += "<|content_text|>";
  return out;
}
struct output_parser {
  enum phase { header, thinking, answer, tool } mode = header;
  std::string pending, content, reasoning, arguments, raw;
  int reasoning_tokens = 0;
  json calls = json::array();
  // BPE tokens can end inside a UTF-8 code point. Hold the suffix until
  // complete.
  std::string complete_bytes() {
    size_t n = pending.size(), first = n;
    while (first > 0 &&
           (static_cast<unsigned char>(pending[first - 1]) & 0xc0) == 0x80)
      --first;
    if (first > 0) {
      unsigned lead = static_cast<unsigned char>(pending[first - 1]);
      size_t width = lead < 128 ? 1 : lead < 224 ? 2 : lead < 240 ? 3 : 4;
      if (n - (first - 1) < width)
        n = first - 1;
    }
    auto result = pending.substr(0, n);
    pending.erase(0, n);
    return result;
  }
  json push(int token, const std::string &piece) {
    raw += piece;
    if (token == 200010 && mode == tool) {
      auto call = json::parse(arguments);
      calls.push_back({{"id", "call_" + std::to_string(calls.size() + 1)},
                       {"type", "function"},
                       {"function",
                        {{"name", call.at("name")},
                         {"arguments", call.at("args").dump()}}}});
      arguments.clear();
      mode = header;
      auto delta = calls.back();
      delta["index"] = calls.size()-1;
      return {{"tool_calls", json::array({delta})}};
    }
    if (token >= 199998) {
      pending.clear();
      if (token == 200008)
        mode = thinking;
      else if (token == 200004)
        mode = answer;
      else if (token == 200049)
        mode = tool;
      else
        mode = header;
      return nullptr;
    }
    if (mode == tool) {
      arguments += piece;
      return nullptr;
    }
    if (mode != thinking && mode != answer)
      return nullptr;
    if (mode == thinking)
      ++reasoning_tokens;
    pending += piece;
    auto bytes = complete_bytes();
    if (bytes.empty())
      return nullptr;
    (mode == thinking ? reasoning : content) += bytes;
    return {{mode == thinking ? "reasoning_content" : "content", bytes}};
  }
};
} // namespace inkling
