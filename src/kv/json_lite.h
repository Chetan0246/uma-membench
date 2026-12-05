// Minimal JSON reader for KV workload profiles.
//
// Scope: enough JSON to describe a workload profile (objects, arrays, strings,
// numbers, booleans, null). It is used *only* to read profiles; no measured path
// ever parses JSON, and results are still written by the existing JSON writer.
// Deliberately small so it can be tested exhaustively (tests/test_json_lite.cpp).

#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace umb::json {

class Value {
 public:
  enum class Type { Null, Bool, Number, String, Array, Object };

  Type type = Type::Null;
  bool boolean = false;
  double number = 0.0;
  std::string text;
  std::vector<Value> array;
  std::map<std::string, Value> object;

  bool is_null() const { return type == Type::Null; }
  bool is_bool() const { return type == Type::Bool; }
  bool is_number() const { return type == Type::Number; }
  bool is_string() const { return type == Type::String; }
  bool is_array() const { return type == Type::Array; }
  bool is_object() const { return type == Type::Object; }

  bool has(std::string_view key) const { return object.find(std::string(key)) != object.end(); }
  const Value& at(std::string_view key) const;

  /// Typed accessors that throw umb::Error{Config} with the key path when the type
  /// is wrong. `path` is only used in the message.
  double as_number(std::string_view path) const;
  std::uint64_t as_uint(std::string_view path) const;
  bool as_bool(std::string_view path) const;
  std::string as_string(std::string_view path) const;
};

/// Parses `text`; throws umb::Error{Config} with a byte offset on malformed input.
Value parse(const std::string& text);

/// Reads and parses a file.
Value parse_file(const std::string& path);

/// Escapes a string for output (used by the profile printer).
std::string escape(std::string_view text);

}  // namespace umb::json
