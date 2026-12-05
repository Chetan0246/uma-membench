#include "json_lite.h"

#include <cstdint>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>

#include "umembench/error.h"

namespace umb::json {
namespace {

class Parser {
 public:
  explicit Parser(const std::string& text) : text_(text) {}

  Value parse_document() {
    skip_ws();
    Value value = parse_value(0);
    skip_ws();
    if (pos_ != text_.size()) fail("trailing characters after the JSON value");
    return value;
  }

 private:
  [[noreturn]] void fail(const std::string& what) const {
    throw Error(ErrorCode::Config, "JSON: " + what + " at byte " + std::to_string(pos_));
  }

  void skip_ws() {
    while (pos_ < text_.size()) {
      const char c = text_[pos_];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  char peek() const { return pos_ < text_.size() ? text_[pos_] : '\0'; }

  void expect(char c) {
    if (pos_ >= text_.size() || text_[pos_] != c) {
      fail(std::string("expected '") + c + "'");
    }
    ++pos_;
  }

  bool literal(const char* word) {
    const std::size_t len = std::string(word).size();
    if (text_.compare(pos_, len, word) != 0) return false;
    pos_ += len;
    return true;
  }

  Value parse_value(int depth) {
    if (depth > 64) fail("nesting deeper than 64 levels");
    skip_ws();
    if (pos_ >= text_.size()) fail("unexpected end of input");

    Value value;
    const char c = peek();
    if (c == '{') {
      value.type = Value::Type::Object;
      ++pos_;
      skip_ws();
      if (peek() == '}') {
        ++pos_;
        return value;
      }
      for (;;) {
        skip_ws();
        const std::string key = parse_string();
        skip_ws();
        expect(':');
        Value member = parse_value(depth + 1);
        if (value.object.count(key) != 0) fail("duplicate key '" + key + "'");
        value.object.emplace(key, std::move(member));
        skip_ws();
        if (peek() == ',') {
          ++pos_;
          continue;
        }
        expect('}');
        break;
      }
      return value;
    }
    if (c == '[') {
      value.type = Value::Type::Array;
      ++pos_;
      skip_ws();
      if (peek() == ']') {
        ++pos_;
        return value;
      }
      for (;;) {
        value.array.push_back(parse_value(depth + 1));
        skip_ws();
        if (peek() == ',') {
          ++pos_;
          continue;
        }
        expect(']');
        break;
      }
      return value;
    }
    if (c == '"') {
      value.type = Value::Type::String;
      value.text = parse_string();
      return value;
    }
    if (literal("true")) {
      value.type = Value::Type::Bool;
      value.boolean = true;
      return value;
    }
    if (literal("false")) {
      value.type = Value::Type::Bool;
      value.boolean = false;
      return value;
    }
    if (literal("null")) return value;
    if (c == '-' || (c >= '0' && c <= '9')) {
      value.type = Value::Type::Number;
      value.number = parse_number();
      return value;
    }
    fail(std::string("unexpected character '") + c + "'");
  }

  std::string parse_string() {
    expect('"');
    std::string out;
    while (pos_ < text_.size()) {
      const char c = text_[pos_++];
      if (c == '"') return out;
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (pos_ >= text_.size()) fail("unterminated escape");
      const char esc = text_[pos_++];
      switch (esc) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          if (pos_ + 4 > text_.size()) fail("truncated \\u escape");
          unsigned code = 0;
          for (int i = 0; i < 4; ++i) {
            const char h = text_[pos_++];
            code <<= 4;
            if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
            else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(h - 'A' + 10);
            else fail("invalid \\u escape");
          }
          // Only ASCII is supported; profiles are plain ASCII in practice.
          if (code < 0x80) {
            out.push_back(static_cast<char>(code));
          } else {
            fail("non-ASCII \\u escape is not supported by this minimal reader");
          }
          break;
        }
        default: fail("invalid escape");
      }
    }
    fail("unterminated string");
  }

  double parse_number() {
    const std::size_t start = pos_;
    if (peek() == '-') ++pos_;
    while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') ++pos_;
    if (peek() == '.') {
      ++pos_;
      while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') ++pos_;
    }
    if (peek() == 'e' || peek() == 'E') {
      ++pos_;
      if (peek() == '+' || peek() == '-') ++pos_;
      while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') ++pos_;
    }
    const std::string token = text_.substr(start, pos_ - start);
    try {
      std::size_t used = 0;
      const double value = std::stod(token, &used);
      if (used != token.size()) fail("malformed number '" + token + "'");
      return value;
    } catch (const Error&) {
      throw;
    } catch (const std::exception&) {
      fail("malformed number '" + token + "'");
    }
  }

  const std::string& text_;
  std::size_t pos_ = 0;
};

}  // namespace

const Value& Value::at(std::string_view key) const {
  const auto it = object.find(std::string(key));
  if (it == object.end()) {
    throw Error(ErrorCode::Config, "JSON: missing key '" + std::string(key) + "'");
  }
  return it->second;
}

double Value::as_number(std::string_view path) const {
  if (!is_number()) throw Error(ErrorCode::Config, "JSON: '" + std::string(path) + "' must be a number");
  return number;
}

std::uint64_t Value::as_uint(std::string_view path) const {
  const double v = as_number(path);
  if (!(v >= 0.0) || std::floor(v) != v) {
    throw Error(ErrorCode::Config,
                "JSON: '" + std::string(path) + "' must be a non-negative integer");
  }
  return static_cast<std::uint64_t>(v);
}

bool Value::as_bool(std::string_view path) const {
  if (!is_bool()) throw Error(ErrorCode::Config, "JSON: '" + std::string(path) + "' must be a boolean");
  return boolean;
}

std::string Value::as_string(std::string_view path) const {
  if (!is_string()) throw Error(ErrorCode::Config, "JSON: '" + std::string(path) + "' must be a string");
  return text;
}

Value parse(const std::string& text) { return Parser(text).parse_document(); }

Value parse_file(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw Error(ErrorCode::Config, "cannot open JSON profile: " + path);
  std::stringstream buffer;
  buffer << in.rdbuf();
  return parse(buffer.str());
}

std::string escape(std::string_view text) {
  std::string out;
  out.reserve(text.size() + 2);
  for (char ch : text) {
    const auto c = static_cast<unsigned char>(ch);
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

}  // namespace umb::json
