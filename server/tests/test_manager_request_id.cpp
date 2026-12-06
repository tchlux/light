#include "light_manager_request_id.h"
#include <cassert>
#include <functional>
#include <string>
#include <vector>

using light_manager::request_id_rewriter;

static void rejects(const std::function<void()> &fn) {
  bool caught = false;
  try { fn(); } catch (const std::invalid_argument &) { caught = true; }
  assert(caught);
}

static void split_test(const std::string &input, const std::string &expected,
                       uint64_t generation = 1, bool request_list = false) {
  for (size_t split = 0; split <= input.size(); ++split) {
    request_id_rewriter parser(generation, request_list);
    auto out = parser.feed(std::string_view(input).substr(0, split));
    out += parser.feed(std::string_view(input).substr(split), true);
    assert(out == expected);
  }
  request_id_rewriter parser(generation, request_list);
  std::string out;
  for (char c : input) out += parser.feed(std::string_view(&c, 1));
  out += parser.feed({}, true);
  assert(out == expected);
}

int main() {
  split_test(" { \"request_id\" : 42, \"text\":\"large \\\"request_id\\\":99\" }\n",
             " { \"request_id\" : 4294967338, \"text\":\"large \\\"request_id\\\":99\" }\n");
  split_test(R"({"request_id":4294967295})", R"({"request_id":4503599627370495})", 1048575);
  split_test(R"({"reque\u0073t_id":1,"nested":{"request_id":2},"array":[{"request_id":3}],"request_id_extra":4})",
             R"({"reque\u0073t_id":4294967297,"nested":{"request_id":2},"array":[{"request_id":3}],"request_id_extra":4})");
  split_test(R"({"request_id":1,"request_id":2})", R"({"request_id":4294967297,"request_id":4294967298})");
  const std::string passthrough = R"({"n":-1.25e+12,"z":0,"s":"\\\"\n\t\u1234","b":true,"f":false,"nil":null,"a":[0,{},[]]})";
  split_test(passthrough, passthrough);
  split_test(R"([{"request_id":1}])", R"([{"request_id":1}])");
  split_test(R"([{"request_id":1,"nested":{"request_id":7}},{"request_id":2}])",
             R"([{"request_id":4294967297,"nested":{"request_id":7}},{"request_id":4294967298}])", 1, true);
  split_test("1.5e-2", "1.5e-2");
  for (const char *id : {"0", "-1", "4294967296", "9999999999999999999999999999999999", "01", "1.0", "1e0", "null", "true", "\"1\"", "{}", "[]"}) {
    const auto input = std::string("{\"request_id\":") + id + "}";
    for (size_t split = 0; split <= input.size(); ++split) rejects([&] {
      request_id_rewriter parser(1);
      parser.feed(std::string_view(input).substr(0, split));
      parser.feed(std::string_view(input).substr(split), true);
    });
  }
  for (const char *input : {"", "{", "{\"request_id\":", "{\"request_id\":1", "{\"a\":true,}", "[1,]", "[1 2]", "{\"a\":01}", "{\"a\":1e}", "{\"a\":tru}", "{}{}", "{\"a\":\"\\q\"}", "{\"a\":\"\\u12\"}"}) {
    rejects([&] { request_id_rewriter parser(1); parser.feed(input, true); });
  }
  rejects([] { request_id_rewriter parser(0); });
  rejects([] { request_id_rewriter parser(1048576); });
  rejects([] { request_id_rewriter parser(1); parser.feed("{}", true); parser.feed(""); });
  rejects([] { request_id_rewriter parser(1); parser.feed(std::string(257, '[')); });
  // A large body is emitted at once per feed, without accumulating in parser state.
  request_id_rewriter parser(7);
  assert(parser.feed("{\"body\":\"") == "{\"body\":\"");
  const std::string body(65536, 'x');
  for (int i = 0; i < 256; ++i) assert(parser.feed(body) == body);
  assert(parser.feed("\",\"request_id\":123}", true) == "\",\"request_id\":30064771195}");
  static_assert(sizeof(request_id_rewriter) < 8192, "parser state must remain bounded");
}
