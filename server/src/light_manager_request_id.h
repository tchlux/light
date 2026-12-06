#ifndef LIGHT_MANAGER_REQUEST_ID_H
#define LIGHT_MANAGER_REQUEST_ID_H

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace light_manager {

// Incremental JSON parser. Rewrite request_id on the root object or on entries of a request list.
// Input/output chunks can be large; retained parser state has a fixed size.
class request_id_rewriter {
  enum class mode { normal, string, number, literal };
  enum class phase { key_or_end, key, colon, value, value_or_end, comma_or_end };
  enum class number_state { minus, zero, integer, dot, fraction, exponent, sign, digits };
  struct frame { bool object = false; phase next = phase::value; bool id = false; };
  std::array<frame, 256> stack_{};
  size_t depth_ = 0;
  uint64_t generation_;
  bool request_list_;
  mode mode_ = mode::normal;
  number_state number_ = number_state::integer;
  bool root_done_ = false, ended_ = false, failed_ = false;
  bool key_ = false, key_match_ = false, escape_ = false, target_ = false;
  size_t key_length_ = 0, literal_position_ = 0;
  unsigned unicode_left_ = 0, unicode_value_ = 0;
  uint64_t id_ = 0;
  const char *literal_ = nullptr;

  [[noreturn]] void invalid() {
    failed_ = true;
    throw std::invalid_argument("invalid JSON or request_id in manager response");
  }
  static bool space(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }
  static bool digit(char c) { return c >= '0' && c <= '9'; }
  static bool delimiter(char c) { return space(c) || c == ',' || c == ']' || c == '}'; }
  void key_character(unsigned c) {
    if (!key_) return;
    constexpr char expected[] = "request_id";
    if (key_length_ >= sizeof(expected)-1 || c != unsigned(expected[key_length_])) key_match_ = false;
    // Saturate: even keys larger than size_t must not wrap into a match.
    if (key_length_ < sizeof(expected)) ++key_length_;
  }
  void complete_value() {
    if (!depth_) { if (root_done_) invalid(); root_done_ = true; return; }
    auto &f = stack_[depth_-1];
    if (f.next != phase::value && f.next != phase::value_or_end) invalid();
    f.next = phase::comma_or_end;
  }
  void finish_number(std::string &out) {
    if (number_ != number_state::zero && number_ != number_state::integer &&
        number_ != number_state::fraction && number_ != number_state::digits) invalid();
    if (target_) {
      if (!id_) invalid();
      out += std::to_string((generation_ << 32) | id_);
    }
    mode_ = mode::normal;
    complete_value();
  }
  void number_character(char c, std::string &out) {
    if (target_) {
      if (!digit(c) || number_ == number_state::zero) invalid();
      id_ = id_ * 10 + unsigned(c-'0');
      if (id_ > UINT32_MAX) invalid();
      number_ = number_state::integer;
      return;
    }
    switch (number_) {
    case number_state::minus:
      if (!digit(c)) invalid();
      number_ = c == '0' ? number_state::zero : number_state::integer; break;
    case number_state::zero: case number_state::integer:
      if (c == '.') number_ = number_state::dot;
      else if (c == 'e' || c == 'E') number_ = number_state::exponent;
      else if (!digit(c) || number_ == number_state::zero) invalid();
      break;
    case number_state::dot:
      if (!digit(c)) invalid();
      number_ = number_state::fraction; break;
    case number_state::fraction:
      if (c == 'e' || c == 'E') number_ = number_state::exponent;
      else if (!digit(c)) invalid();
      break;
    case number_state::exponent:
      if (c == '+' || c == '-') number_ = number_state::sign;
      else if (digit(c)) number_ = number_state::digits;
      else invalid();
      break;
    case number_state::sign:
      if (!digit(c)) invalid();
      number_ = number_state::digits; break;
    case number_state::digits: if (!digit(c)) invalid(); break;
    }
    out += c;
  }
  void string_character(char c) {
    if (unicode_left_) {
      unsigned d;
      if (digit(c)) d = unsigned(c-'0');
      else if (c >= 'a' && c <= 'f') d = unsigned(c-'a'+10);
      else if (c >= 'A' && c <= 'F') d = unsigned(c-'A'+10);
      else invalid();
      unicode_value_ = unicode_value_ * 16 + d;
      if (!--unicode_left_) key_character(unicode_value_);
      return;
    }
    if (escape_) {
      escape_ = false;
      if (c == 'u') { unicode_left_ = 4; unicode_value_ = 0; return; }
      unsigned decoded;
      switch (c) {
      case '"': case '\\': case '/': decoded = unsigned(c); break;
      case 'b': decoded = 8; break; case 'f': decoded = 12; break;
      case 'n': decoded = 10; break; case 'r': decoded = 13; break;
      case 't': decoded = 9; break; default: invalid();
      }
      key_character(decoded);
      return;
    }
    if (static_cast<unsigned char>(c) < 32) invalid();
    if (c == '\\') { escape_ = true; return; }
    if (c != '"') { key_character(static_cast<unsigned char>(c)); return; }
    mode_ = mode::normal;
    if (!key_) { complete_value(); return; }
    auto &f = stack_[depth_-1];
    const bool entry = request_list_ ? depth_ == 2 && !stack_[0].object : depth_ == 1;
    f.id = entry && key_match_ && key_length_ == 10;
    f.next = phase::colon;
  }
  void begin_string(bool key) {
    mode_ = mode::string; key_ = key; key_match_ = true; key_length_ = 0;
    escape_ = false; unicode_left_ = 0;
  }
  void normal_character(char c, std::string &out) {
    if (space(c)) { out += c; return; }
    if (!depth_ && root_done_) invalid();
    if (depth_) {
      auto &f = stack_[depth_-1];
      if ((c == '}' && f.object && (f.next == phase::key_or_end || f.next == phase::comma_or_end)) ||
          (c == ']' && !f.object && (f.next == phase::value_or_end || f.next == phase::comma_or_end))) {
        --depth_; out += c; return;
      }
      if (f.next == phase::comma_or_end) {
        if (c != ',') invalid();
        f.next = f.object ? phase::key : phase::value; out += c; return;
      }
      if (f.next == phase::key || f.next == phase::key_or_end) {
        if (c != '"') invalid();
        begin_string(true); out += c; return;
      }
      if (f.next == phase::colon) {
        if (c != ':') invalid();
        f.next = phase::value; out += c; return;
      }
    }
    target_ = depth_ && stack_[depth_-1].object && stack_[depth_-1].id;
    if (target_ && !digit(c)) invalid();
    if (digit(c) || c == '-') {
      mode_ = mode::number;
      number_ = c == '-' ? number_state::minus : c == '0' ? number_state::zero : number_state::integer;
      id_ = digit(c) ? unsigned(c-'0') : 0;
      if (!target_) out += c;
      return;
    }
    if (c == '"') { begin_string(false); out += c; return; }
    if (c == '{' || c == '[') {
      if (depth_ == stack_.size()) invalid();
      complete_value();
      stack_[depth_++] = { c == '{', c == '{' ? phase::key_or_end : phase::value_or_end, false };
      out += c; return;
    }
    literal_ = c == 't' ? "true" : c == 'f' ? "false" : c == 'n' ? "null" : nullptr;
    if (!literal_) invalid();
    mode_ = mode::literal; literal_position_ = 1; out += c;
  }

public:
  explicit request_id_rewriter(uint64_t generation, bool request_list = false)
      : generation_(generation), request_list_(request_list) {
    if (!generation || generation > 1048575) invalid();
  }
  std::string feed(std::string_view chunk, bool final = false) {
    if (failed_ || ended_) invalid();
    std::string out;
    out.reserve(chunk.size());
    for (char c : chunk) {
      if (mode_ == mode::string) { string_character(c); out += c; continue; }
      if (mode_ == mode::number) {
        if (!delimiter(c)) { number_character(c, out); continue; }
        finish_number(out);
      }
      if (mode_ == mode::literal) {
        if (c != literal_[literal_position_]) invalid();
        out += c;
        if (!literal_[++literal_position_]) { mode_ = mode::normal; complete_value(); }
        continue;
      }
      normal_character(c, out);
    }
    if (final) {
      if (mode_ == mode::number) finish_number(out);
      if (mode_ != mode::normal || depth_ || !root_done_) invalid();
      ended_ = true;
    }
    return out;
  }
};

using rewriter = request_id_rewriter;
} // namespace light_manager
#endif
