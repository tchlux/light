#ifndef LIGHT_OPENAI_CHAT_H
#define LIGHT_OPENAI_CHAT_H

#include "json.hpp"
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace light_openai {
using json = nlohmann::json;
inline constexpr const char *template_renderer_version = "qwen3.8-xml-tools-v3";
inline constexpr const char *template_contract_revision =
    "Qwen3.8-27B@412f8b6bd7f5e922bea27645dcc3c80246b7f6a8";

struct api_error : std::runtime_error {
  int status;
  std::string type, code, param;
  api_error(int s, std::string m, std::string t = "invalid_request_error",
            std::string c = "invalid_request", std::string p = {})
      : std::runtime_error(std::move(m)), status(s), type(std::move(t)),
        code(std::move(c)), param(std::move(p)) {}
};

inline uint32_t parse_priority(const json &value) {
  if (!value.is_number_integer() || value < 0 || value > UINT32_MAX)
    throw api_error(400, "priority must be an integer from 0 through 4294967295.",
                    "invalid_request_error", "invalid_priority", "priority");
  return value.get<uint32_t>();
}

struct limits {
  uint32_t requests = 256, messages = 128, images = 4;
  uint64_t request_bytes = 8ull * 1024ull * 1024ull;
  uint32_t message_bytes = 1024u * 1024u, output_tokens = UINT32_MAX;
};

struct tool_definition {
  std::string name;
  json parameters;
};

struct parsed {
  std::string model, prompt;
  std::string template_renderer = template_renderer_version;
  std::vector<std::string> images;
  std::vector<tool_definition> tools;
  uint32_t maximum = 0, priority = 0;
  bool maximum_explicit = false;
  bool stream = false, include_usage = false, has_tools = false,
       enable_thinking = true, preserve_thinking = true,
       parallel_tool_calls = true;
  std::string reasoning_effort = "xhigh";
  uint64_t seed = 0;
  double temperature = 1.0, top_p = 0.95, presence_penalty = 1.5;
  uint32_t top_k = 20;
};

inline std::string trim(const std::string &value) {
  size_t first = 0, last = value.size();
  while (first < last && std::isspace((unsigned char)value[first])) ++first;
  while (last > first && std::isspace((unsigned char)value[last - 1])) --last;
  return value.substr(first, last - first);
}

inline const tool_definition *find_tool(const std::vector<tool_definition> &tools,
                                         const std::string &name) {
  for (const auto &tool : tools)
    if (tool.name == name) return &tool;
  return nullptr;
}

inline bool schema_type_matches(const json &value, const std::string &type) {
  if (type == "object") return value.is_object();
  if (type == "array") return value.is_array();
  if (type == "string") return value.is_string();
  if (type == "integer") return value.is_number_integer();
  if (type == "number") return value.is_number();
  if (type == "boolean") return value.is_boolean();
  if (type == "null") return value.is_null();
  return true;
}

inline void validate_schema(const json &value, const json &schema,
                            const std::string &param) {
  if (!schema.is_object()) return;
  if (schema.contains("enum")) {
    if (!schema["enum"].is_array())
      throw api_error(400, "Tool parameter enum must be an array.",
                      "invalid_request_error", "invalid_tool_schema", param);
    bool found = false;
    for (const auto &candidate : schema["enum"])
      if (candidate == value) { found = true; break; }
    if (!found)
      throw api_error(422, "Tool argument is outside the declared enum.",
                      "invalid_request_error", "invalid_tool_arguments", param);
  }
  if (schema.contains("type")) {
    bool matches = false;
    const json &type = schema["type"];
    if (type.is_string()) matches = schema_type_matches(value, type.get<std::string>());
    else if (type.is_array())
      for (const auto &item : type)
        if (item.is_string() && schema_type_matches(value, item.get<std::string>())) {
          matches = true; break;
        }
    if (!matches)
      throw api_error(422, "Tool argument does not match the declared type.",
                      "invalid_request_error", "invalid_tool_arguments", param);
  }
  if (value.is_object() && schema.contains("properties")) {
    if (!schema["properties"].is_object())
      throw api_error(400, "Tool schema properties must be an object.",
                      "invalid_request_error", "invalid_tool_schema", param);
    const bool allow_extra = !schema.contains("additionalProperties") ||
                             !schema["additionalProperties"].is_boolean() ||
                             schema["additionalProperties"].get<bool>();
    if (schema.contains("required")) {
      if (!schema["required"].is_array())
        throw api_error(400, "Tool schema required must be an array.",
                        "invalid_request_error", "invalid_tool_schema", param);
      for (const auto &required : schema["required"])
        if (!required.is_string() || !value.contains(required.get<std::string>()))
          throw api_error(422, "Tool call is missing a required argument.",
                          "invalid_request_error", "invalid_tool_arguments", param);
    }
    for (auto it = value.begin(); it != value.end(); ++it) {
      if (!schema["properties"].contains(it.key())) {
        if (!allow_extra)
          throw api_error(422, "Tool call contains an undeclared argument.",
                          "invalid_request_error", "invalid_tool_arguments", param);
        continue;
      }
      validate_schema(it.value(), schema["properties"][it.key()], param + "." + it.key());
    }
  }
  if (value.is_array() && schema.contains("items"))
    for (size_t i = 0; i < value.size(); ++i)
      validate_schema(value[i], schema["items"], param + "[" + std::to_string(i) + "]");
}

inline void reject_controls(const std::string &text, const std::string &param) {
  if (text.find("<|") != std::string::npos)
    throw api_error(400, "Message text contains a reserved model control token.",
                    "invalid_request_error", "control_token_injection", param);
}

inline std::string content(const json &value, const std::string &role,
                           parsed &out, const limits &lim, size_t index) {
  const std::string param = "messages[" + std::to_string(index) + "].content";
  if (value.is_null()) return {};
  if (value.is_string()) {
    std::string text = value.get<std::string>();
    if (text.size() > lim.message_bytes)
      throw api_error(400, "Message exceeds the configured byte limit.",
                      "invalid_request_error", "message_too_large", param);
    reject_controls(text, param);
    return text;
  }
  if (!value.is_array())
    throw api_error(400, "Message content must be a string or an array.",
                    "invalid_request_error", "invalid_message_content", param);
  std::string rendered;
  for (size_t part_index = 0; part_index < value.size(); ++part_index) {
    const json &part = value[part_index];
    if (!part.is_object() || !part.contains("type") || !part["type"].is_string())
      throw api_error(400, "Each content part must have a string type.",
                      "invalid_request_error", "invalid_content_part", param);
    const std::string type = part["type"].get<std::string>();
    if (type == "text") {
      if (!part.contains("text") || !part["text"].is_string())
        throw api_error(400, "A text part requires a string text field.",
                        "invalid_request_error", "invalid_content_part", param);
      std::string text = part["text"].get<std::string>();
      reject_controls(text, param);
      rendered += text;
    } else if (type == "image_url") {
      if (role != "user")
        throw api_error(400, "Images are supported only in user messages.",
                        "invalid_request_error", "unsupported_image_role", param);
      if (!part.contains("image_url") || !part["image_url"].is_object() ||
          !part["image_url"].contains("url") ||
          !part["image_url"]["url"].is_string())
        throw api_error(400, "An image_url part requires image_url.url.",
                        "invalid_request_error", "invalid_image_url", param);
      const auto allowed = std::set<std::string>{"type", "image_url"};
      for (auto it = part.begin(); it != part.end(); ++it)
        if (!allowed.count(it.key()))
          throw api_error(400, "Unsupported image content-part field: " + it.key(),
                          "invalid_request_error", "unsupported_field", param);
      const json &image = part["image_url"];
      for (auto it = image.begin(); it != image.end(); ++it)
        if (it.key() != "url" && it.key() != "detail")
          throw api_error(400, "Unsupported image_url field: " + it.key(),
                          "invalid_request_error", "unsupported_field", param);
      if (image.contains("detail") && image["detail"] != "auto")
        throw api_error(400, "Only image detail 'auto' is supported.",
                        "invalid_request_error", "unsupported_value", param);
      if (out.images.size() >= lim.images)
        throw api_error(400, "Request exceeds the configured image limit.",
                        "invalid_request_error", "too_many_images", param);
      out.images.push_back(image["url"].get<std::string>());
      rendered += "<|image|>";
    } else {
      throw api_error(400, "Unsupported content-part type: " + type,
                      "invalid_request_error", "unsupported_content_type", param);
    }
  }
  if (rendered.size() > lim.message_bytes + out.images.size() * 9u)
    throw api_error(400, "Message exceeds the configured byte limit.",
                    "invalid_request_error", "message_too_large", param);
  return rendered;
}

inline std::string tool_call(const json &call, const std::string &param,
                             const std::vector<tool_definition> &tools) {
  if (!call.is_object() || call.value("type", "") != "function" ||
      !call.contains("function") || !call["function"].is_object())
    throw api_error(400, "Only function tool calls are supported.",
                    "invalid_request_error", "unsupported_tool_call", param);
  const json &fn = call["function"];
  if (!fn.contains("name") || !fn["name"].is_string() ||
      !fn.contains("arguments") ||
      !(fn["arguments"].is_string() || fn["arguments"].is_object()))
    throw api_error(400, "Tool calls require function name and object arguments.",
                    "invalid_request_error", "invalid_tool_call", param);
  const std::string name = fn["name"].get<std::string>();
  const tool_definition *definition = find_tool(tools, name);
  if (!definition)
    throw api_error(422, "Tool call names an undeclared function: " + name,
                    "invalid_request_error", "unknown_tool", param);
  json args;
  try {
    args = fn["arguments"].is_object()
               ? fn["arguments"] : json::parse(fn["arguments"].get<std::string>());
  } catch (...) { throw api_error(400, "Tool-call arguments must be valid JSON.",
                                "invalid_request_error", "invalid_tool_arguments", param); }
  if (!args.is_object())
    throw api_error(422, "Tool-call arguments must decode to an object.",
                    "invalid_request_error", "invalid_tool_arguments", param);
  validate_schema(args, definition->parameters, param + ".arguments");
  std::string result = "<tool_call>\n<function=" + name + ">\n";
  for (auto it = args.begin(); it != args.end(); ++it)
    result += "<parameter=" + it.key() + ">\n" +
              (it.value().is_string() ? it.value().get<std::string>() : it.value().dump()) +
              "\n</parameter>\n";
  return result + "</function>\n</tool_call>";
}

inline parsed parse(const json &body, const limits &lim,
                    const std::string &loaded_model,
                    const std::string &template_variant = "pinned") {
  if (!body.is_object())
    throw api_error(400, "Request body must be a JSON object.");
  if (template_variant != "pinned" && template_variant != "legacy")
    throw api_error(500, "Unsupported template renderer variant.",
                    "server_error", "invalid_template_variant");
  parsed out;
  out.template_renderer = std::string(template_renderer_version) +
                          (template_variant == "legacy" ? "-legacy" : "");
  static const std::set<std::string> fields = {
      "model", "messages", "max_tokens", "max_completion_tokens", "stream",
      "stream_options", "seed", "temperature", "top_p", "n", "stop",
      "top_k", "presence_penalty", "tools", "tool_choice",
      "parallel_tool_calls", "user", "reasoning_effort",
      "chat_template_kwargs", "priority"};
  for (auto it = body.begin(); it != body.end(); ++it)
    if (!fields.count(it.key()))
      throw api_error(400, "Unsupported request field: " + it.key(),
                      "invalid_request_error", "unsupported_field", it.key());
  if (!body.contains("model") || !body["model"].is_string())
    throw api_error(400, "model is required and must be a string.",
                    "invalid_request_error", "invalid_model", "model");
  if (body.contains("priority")) out.priority = parse_priority(body["priority"]);
  out.model = body["model"].get<std::string>();
  if (out.model != loaded_model)
    throw api_error(404, "The requested model is not loaded.",
                    "invalid_request_error", "model_not_found", "model");
  if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty())
    throw api_error(400, "messages must be a non-empty array.",
                    "invalid_request_error", "invalid_messages", "messages");
  if (body["messages"].size() > lim.messages)
    throw api_error(400, "Request exceeds the configured message limit.",
                    "invalid_request_error", "too_many_messages", "messages");
  if (body.contains("n") && body["n"] != 1)
    throw api_error(400, "Only n=1 is supported.", "invalid_request_error",
                    "unsupported_value", "n");
  bool reasoning_effort_set = false;
  if (body.contains("reasoning_effort")) {
    if (!body["reasoning_effort"].is_string())
      throw api_error(400, "reasoning_effort must be a supported string.",
                      "invalid_request_error", "unsupported_reasoning_effort",
                      "reasoning_effort");
    const std::string effort = body["reasoning_effort"].get<std::string>();
    static const std::set<std::string> efforts = {
        "none", "minimal", "low", "medium", "high", "xhigh"};
    if (!efforts.count(effort))
      throw api_error(400, "Unsupported reasoning_effort value.",
                      "invalid_request_error", "unsupported_reasoning_effort",
                      "reasoning_effort");
    out.enable_thinking = effort != "none";
    out.reasoning_effort = effort == "minimal" ? "low" :
                           (effort == "high" ? "xhigh" : effort);
    reasoning_effort_set = true;
  }
  if (body.contains("chat_template_kwargs")) {
    const json &kwargs = body["chat_template_kwargs"];
    if (!kwargs.is_object())
      throw api_error(400, "chat_template_kwargs must be an object.",
                      "invalid_request_error", "invalid_chat_template_kwargs",
                      "chat_template_kwargs");
    for (auto it = kwargs.begin(); it != kwargs.end(); ++it)
      if (it.key() != "enable_thinking" && it.key() != "preserve_thinking")
        throw api_error(400, "Unsupported chat_template_kwargs field: " + it.key(),
                        "invalid_request_error", "unsupported_field",
                        "chat_template_kwargs." + it.key());
    if (kwargs.contains("enable_thinking")) {
      if (!kwargs["enable_thinking"].is_boolean())
        throw api_error(400, "enable_thinking must be Boolean.",
                        "invalid_request_error", "invalid_chat_template_kwargs",
                        "chat_template_kwargs.enable_thinking");
      const bool enabled = kwargs["enable_thinking"].get<bool>();
      if (reasoning_effort_set && enabled != out.enable_thinking)
        throw api_error(400, "reasoning_effort conflicts with chat_template_kwargs.enable_thinking.",
                        "invalid_request_error", "conflicting_reasoning_mode",
                        "chat_template_kwargs.enable_thinking");
      out.enable_thinking = enabled;
    }
    if (kwargs.contains("preserve_thinking")) {
      if (!kwargs["preserve_thinking"].is_boolean())
        throw api_error(400, "preserve_thinking must be Boolean.",
                        "invalid_request_error", "invalid_chat_template_kwargs",
                        "chat_template_kwargs.preserve_thinking");
      out.preserve_thinking = kwargs["preserve_thinking"].get<bool>();
    }
  }
  auto number = [&](const char *name, double fallback, double low,
                    double high, bool exclude_low = false) {
    if (!body.contains(name)) return fallback;
    if (!body[name].is_number())
      throw api_error(400, std::string(name) + " must be a number.",
                      "invalid_request_error", "invalid_sampling", name);
    const double value = body[name].get<double>();
    if (!std::isfinite(value) || value > high ||
        (exclude_low ? value <= low : value < low))
      throw api_error(400, std::string(name) + " is outside its supported range.",
                      "invalid_request_error", "invalid_sampling", name);
    return value;
  };
  out.temperature = number("temperature", out.enable_thinking ? 1.0 : 0.7,
                           0.0, 2.0);
  out.top_p = number("top_p", out.enable_thinking ? 0.95 : 0.8,
                     0.0, 1.0, true);
  out.presence_penalty = number("presence_penalty", 1.5, -2.0, 2.0);
  if (body.contains("top_k")) {
    if (!body["top_k"].is_number_integer() ||
        body["top_k"].get<int64_t>() <= 0 ||
        body["top_k"].get<int64_t>() > 248320)
      throw api_error(400, "top_k must be an integer from 1 through 248320.",
                      "invalid_request_error", "invalid_sampling", "top_k");
    out.top_k = body["top_k"].get<uint32_t>();
  }
  if (body.contains("stop") && !body["stop"].is_null())
    throw api_error(400, "Custom stop sequences are not supported.",
                    "invalid_request_error", "unsupported_field", "stop");
  const bool explicit_maximum = body.contains("max_completion_tokens") || body.contains("max_tokens");
  out.maximum_explicit = explicit_maximum;
  out.maximum = body.value("max_completion_tokens", body.value("max_tokens", 0u));
  if ((explicit_maximum && !out.maximum) || out.maximum > lim.output_tokens)
    throw api_error(400, "max_completion_tokens must be positive and within any configured operator limit.",
                    "invalid_request_error", "invalid_output_limit", "max_completion_tokens");
  if (!explicit_maximum && lim.output_tokens != UINT32_MAX)
    out.maximum = lim.output_tokens;
  out.stream = body.value("stream", false); out.seed = body.value("seed", 0ull);
  if (body.contains("stream_options")) {
    if (!out.stream || !body["stream_options"].is_object())
      throw api_error(400, "stream_options requires stream=true.",
                      "invalid_request_error", "invalid_stream_options", "stream_options");
    for (auto it = body["stream_options"].begin(); it != body["stream_options"].end(); ++it)
      if (it.key() != "include_usage")
        throw api_error(400, "Unsupported stream_options field: " + it.key(),
                        "invalid_request_error", "unsupported_field", "stream_options");
    out.include_usage = body["stream_options"].value("include_usage", false);
  }
  if (body.contains("tool_choice") && body["tool_choice"] != "auto" && body["tool_choice"] != "none")
    throw api_error(400, "Only tool_choice 'auto' or 'none' is supported.",
                    "invalid_request_error", "unsupported_tool_choice", "tool_choice");
  const bool use_tools = body.contains("tools") && body.value("tool_choice", "auto") != "none";
  out.has_tools = use_tools;
  if (body.contains("parallel_tool_calls")) {
    if (!body["parallel_tool_calls"].is_boolean())
      throw api_error(400, "parallel_tool_calls must be Boolean.",
                      "invalid_request_error", "invalid_tool_choice", "parallel_tool_calls");
    out.parallel_tool_calls = body["parallel_tool_calls"].get<bool>();
  }
  if (use_tools && out.stream)
    throw api_error(400, "Streaming function-tool generation is not supported.",
                    "invalid_request_error", "unsupported_combination", "stream");
  if (body.contains("tools")) {
    if (!body["tools"].is_array() || body["tools"].empty())
      throw api_error(400, "tools must be a non-empty array.", "invalid_request_error", "invalid_tools", "tools");
    for (size_t i = 0; i < body["tools"].size(); ++i) {
      const auto &tool = body["tools"][i];
      if (!tool.is_object() || tool.value("type", "") != "function")
        throw api_error(400, "Only function tools are supported.", "invalid_request_error", "unsupported_tool", "tools");
      if (!tool.contains("function") || !tool["function"].is_object() ||
          !tool["function"].contains("name") || !tool["function"]["name"].is_string())
        throw api_error(400, "Function tools require a name.",
                        "invalid_request_error", "invalid_tool_schema", "tools");
      const json &fn = tool["function"];
      const std::string name = fn["name"].get<std::string>();
      if (name.empty() || name.find_first_of("<> =\t\r\n") != std::string::npos)
        throw api_error(400, "Function tool name contains unsupported characters.",
                        "invalid_request_error", "invalid_tool_schema", "tools");
      if (find_tool(out.tools, name))
        throw api_error(400, "Function tool names must be unique.",
                        "invalid_request_error", "invalid_tool_schema", "tools");
      json parameters = fn.value("parameters", json::object({{"type", "object"}}));
      if (!parameters.is_object())
        throw api_error(400, "Function tool parameters must be a JSON schema object.",
                        "invalid_request_error", "invalid_tool_schema", "tools");
      out.tools.push_back({name, std::move(parameters)});
    }
  }
  std::string messages;
  bool seen_non_system = false, tool_group_open = false;
  std::map<std::string, std::string> pending_calls;
  for (size_t i = 0; i < body["messages"].size(); ++i) {
    const json &m = body["messages"][i];
    if (!m.is_object() || !m.contains("role") || !m["role"].is_string() || !m.contains("content"))
      throw api_error(400, "Each message requires role and content.", "invalid_request_error", "invalid_message", "messages");
    std::string role = m["role"].get<std::string>();
    std::set<std::string> message_fields{"role", "content", "name"};
    if (role == "assistant") message_fields.insert("tool_calls");
    if (role == "assistant") message_fields.insert("reasoning_content");
    if (role == "tool") message_fields.insert("tool_call_id");
    for (auto it = m.begin(); it != m.end(); ++it)
      if (!message_fields.count(it.key()))
        throw api_error(400, "Unsupported message field: " + it.key(),
                        "invalid_request_error", "unsupported_field",
                        "messages[" + std::to_string(i) + "]." + it.key());
    std::string text = trim(content(m["content"], role, out, lim, i));
    const bool instruction = role == "system" || role == "developer";
    if (!instruction) seen_non_system = true;
    if (role != "tool" && !instruction && !pending_calls.empty())
      throw api_error(422, "Every assistant tool call must have a matching tool result.",
                      "invalid_request_error", "unmatched_tool_call", "messages");
    if (role != "tool" && tool_group_open) {
      messages += "<|im_end|>\n";
      tool_group_open = false;
    }
    // Preserve instruction boundaries and order. Qwen uses the system role
    // for both system and developer instructions.
    if (instruction) messages += "<|im_start|>system\n" + text + "<|im_end|>\n";
    else if (role == "user") messages += "<|im_start|>user\n" + text + "<|im_end|>\n";
    else if (role == "assistant") {
      if (m.contains("reasoning_content") && !m["reasoning_content"].is_null() &&
          !m["reasoning_content"].is_string())
        throw api_error(400, "reasoning_content must be a string.",
                        "invalid_request_error", "invalid_message", "messages[" + std::to_string(i) + "]");
      const std::string reasoning =
          (m.contains("reasoning_content") && m["reasoning_content"].is_string())
              ? trim(m["reasoning_content"].get<std::string>()) : "";
      if (out.preserve_thinking)
        messages += "<|im_start|>assistant\n<think>\n" + reasoning + "\n</think>\n\n" + text;
      else
        messages += "<|im_start|>assistant\n" + text;
      if (m.contains("tool_calls")) {
        if (!m["tool_calls"].is_array() || m["tool_calls"].empty())
          throw api_error(400, "tool_calls must be a non-empty array.",
                          "invalid_request_error", "invalid_tool_call", "messages[" + std::to_string(i) + "].tool_calls");
        size_t rendered_call_index = 0u;
        for (const auto &call : m["tool_calls"]) {
          const std::string call_param = "messages[" + std::to_string(i) + "].tool_calls";
          if (!call.is_object() || !call.contains("id") || !call["id"].is_string() ||
              call["id"].get<std::string>().empty())
            throw api_error(400, "Every tool call requires a non-empty id.",
                            "invalid_request_error", "invalid_tool_call", call_param);
          const std::string id = call["id"].get<std::string>();
          if (pending_calls.count(id))
            throw api_error(422, "Tool call ids must be unique.",
                            "invalid_request_error", "duplicate_tool_call_id", call_param);
          const std::string rendered_call = tool_call(call, call_param, out.tools);
          pending_calls[id] = call["function"]["name"].get<std::string>();
          if (!out.parallel_tool_calls && pending_calls.size() > 1u)
            throw api_error(422, "parallel_tool_calls=false allows one pending call.",
                            "invalid_request_error", "parallel_tool_calls_disabled", call_param);
          messages += (rendered_call_index++ == 0u
                           ? (text.empty() ? "" : "\n\n")
                           : "\n") + rendered_call;
        }
      }
      messages += "<|im_end|>\n";
    } else if (role == "tool") {
      if (!m.contains("tool_call_id") || !m["tool_call_id"].is_string())
        throw api_error(400, "Tool messages require tool_call_id.", "invalid_request_error", "invalid_tool_message", "messages");
      const std::string id = m["tool_call_id"].get<std::string>();
      if (pending_calls.empty() || !pending_calls.count(id))
        throw api_error(422, "Tool result does not match a pending tool call.",
                        "invalid_request_error", "unmatched_tool_result", "messages[" + std::to_string(i) + "].tool_call_id");
      pending_calls.erase(id);
      if (!tool_group_open) { messages += "<|im_start|>user"; tool_group_open = true; }
      messages += "\n<tool_response>\n" + text + "\n</tool_response>";
    } else throw api_error(400, "Unsupported message role: " + role, "invalid_request_error", "unsupported_role", "messages");
  }
  if (tool_group_open) messages += "<|im_end|>\n";
  if (!pending_calls.empty())
    throw api_error(422, "Every assistant tool call must have a matching tool result.",
                    "invalid_request_error", "unmatched_tool_call", "messages");
  if (!seen_non_system) throw api_error(400, "At least one non-system message is required.", "invalid_request_error", "invalid_messages", "messages");
  std::string reasoning_instructions;
  if (out.enable_thinking && out.reasoning_effort == "xhigh")
    reasoning_instructions = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
  else if (out.enable_thinking && out.reasoning_effort == "low")
    reasoning_instructions = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";
  std::string prefix;
  if (use_tools) {
    prefix = "<|im_start|>system\n" +
             (reasoning_instructions.empty() ? "" : reasoning_instructions + "\n\n") +
             "# Tools\n\nYou have access to the following functions:\n\n<tools>";
    for (size_t i = 0; i < body["tools"].size(); ++i)
      prefix += "\n" + body["tools"][i].dump();
    if (template_variant == "legacy")
      prefix += "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>";
    else
      prefix += "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";
    prefix += "<|im_end|>\n";
  } else if (!reasoning_instructions.empty()) {
    prefix = "<|im_start|>system\n" + reasoning_instructions +
             "<|im_end|>\n";
  }
  out.prompt = prefix + messages + "<|im_start|>assistant\n" +
               (out.enable_thinking ? "<think>\n" :
                                      "<think>\n\n</think>\n\n");
  return out;
}

inline json error_body(const api_error &e, const std::string &request_id) {
  return {{"error", {{"message", e.what()}, {"type", e.type},
                     {"param", e.param.empty() ? json(nullptr) : json(e.param)},
                     {"code", e.code}, {"request_id", request_id}}}};
}
} // namespace light_openai
#endif
