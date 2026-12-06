#include "tool_protocol.h"
#include <cassert>

using light_openai::json;

int main() {
  const std::vector<light_openai::tool_definition> tools = {
      {"read_file", json::object({{"type", "object"}})}};
  json calls;
  std::string content, error;
  assert(light_tool_protocol::parse_output("answer", tools, true, calls,
                                           content, error) ==
         light_tool_protocol::output_kind::none);
  assert(content == "answer");

  const std::vector<light_openai::tool_definition> typed = {
      {"read_file", {{"type", "object"},
                      {"properties", {{"path", {{"type", "string"}}},
                                       {"line_start", {{"type", "integer"}}}}},
                      {"required", json::array({"path"})},
                      {"additionalProperties", false}}}};
  const std::string valid =
      "before\n<tool_call>\n<function=read_file>\n"
      "<parameter=path>\nfile.txt\n</parameter>\n"
      "<parameter=line_start>\n3\n</parameter>\n"
      "</function>\n</tool_call>";
  assert(light_tool_protocol::parse_output(valid, typed, true, calls, content,
                                           error) ==
         light_tool_protocol::output_kind::valid);
  assert(content == "before");
  assert(calls.size() == 1 && calls[0]["function"]["name"] == "read_file");
  assert(json::parse(calls[0]["function"]["arguments"].get<std::string>())[
             "line_start"] == 3);

  assert(light_tool_protocol::parse_output(
             "<tool_call>\n<function=run_1_command>\n</function>\n</tool_call>",
             typed, true, calls, content, error) ==
         light_tool_protocol::output_kind::malformed);
  assert(error.find("unknown tool") != std::string::npos);
  assert(light_tool_protocol::parse_output(
             valid + " trailing", typed, true, calls, content, error) ==
         light_tool_protocol::output_kind::malformed);
  assert(light_tool_protocol::parse_output(
             "<tool_call>\n<function=read_file>\n"
             "<parameter=path>\nx\n</parameter>\n"
             "<parameter=path>\ny\n</parameter>\n"
             "</function>\n</tool_call>",
             typed, true, calls, content, error) ==
         light_tool_protocol::output_kind::malformed);
  assert(light_tool_protocol::parse_output(
             "<tool_call>\n<function=read_file>\n</function>\n</tool_call>",
             typed, true, calls, content, error) ==
         light_tool_protocol::output_kind::malformed);
  const std::string two =
      "<tool_call>\n<function=read_file>\n<parameter=path>\nx\n</parameter>\n"
      "</function>\n</tool_call>\n<tool_call>\n<function=read_file>\n"
      "<parameter=path>\ny\n</parameter>\n</function>\n</tool_call>";
  assert(light_tool_protocol::parse_output(two, typed, false, calls, content,
                                           error) ==
         light_tool_protocol::output_kind::malformed);
  return 0;
}
