// Minimal JSON reader used for KV workload profiles.

#include <cstdio>
#include <fstream>
#include <string>

#include "test_framework.h"
#include "json_lite.h"
#include "umembench/error.h"

using namespace umb;

TEST(json_parses_nested_profile_documents) {
  const std::string text = R"({
    "name": "tiny",
    "geometry": {"tokens": 512, "layers": 2, "kv_heads": 4, "head_dim": 64,
                 "dtype": "fp16", "block_tokens": 16},
    "workload": {"op": "gather", "access": "random", "selection_ratio": 0.125,
                 "selected_blocks": 0},
    "run": {"threads": 3, "warmup": 1, "repetitions": 5, "seed": 7,
            "max_size": "1GiB", "validate": true},
    "flags": ["a", "b"]
  })";
  const json::Value doc = json::parse(text);
  CHECK(doc.is_object());
  CHECK(doc.at("name").as_string("name") == "tiny");
  CHECK(doc.at("geometry").at("tokens").as_uint("g.tokens") == 512);
  CHECK(doc.at("workload").at("access").as_string("w.access") == "random");
  CHECK_NEAR(doc.at("workload").at("selection_ratio").as_number("w.ratio"), 0.125, 1e-12);
  CHECK(doc.at("run").at("validate").as_bool("r.validate"));
  CHECK(doc.at("run").at("max_size").as_string("r.max_size") == "1GiB");
  CHECK(doc.at("flags").array.size() == 2);
  CHECK(!doc.has("missing"));
}

TEST(json_handles_escapes_and_numbers) {
  const json::Value v = json::parse(R"({"s":"a\"b\\c\n\t\/","n":-1.5e3,"z":0})");
  CHECK(v.at("s").as_string("s") == "a\"b\\c\n\t/");
  CHECK_NEAR(v.at("n").as_number("n"), -1500.0, 1e-9);
  CHECK(v.at("z").as_uint("z") == 0);
}

TEST(json_rejects_malformed_input_with_a_position) {
  for (const char* bad : {"{", "{\"a\":}", "{\"a\":1,}", "[1,]", "{\"a\":1} trailing",
                          "{\"a\":1,\"a\":2}", "nul", "\"unterminated", "{\"a\":1.2.3}"}) {
    bool threw = false;
    std::string message;
    try {
      json::parse(bad);
    } catch (const Error& e) {
      threw = true;
      message = e.what();
    }
    if (!threw) std::printf("  should have failed: %s\n", bad);
    CHECK(threw);
    CHECK(message.find("byte") != std::string::npos);
  }
}

TEST(json_typed_accessors_reject_wrong_types) {
  const json::Value v = json::parse(R"({"n":3,"s":"x","b":true,"f":1.5})");
  CHECK_THROWS_CODE(v.at("s").as_number("s"), ErrorCode::Config);
  CHECK_THROWS_CODE(v.at("n").as_string("n"), ErrorCode::Config);
  CHECK_THROWS_CODE(v.at("b").as_uint("b"), ErrorCode::Config);
  CHECK_THROWS_CODE(v.at("f").as_uint("f"), ErrorCode::Config);  // not an integer
  CHECK_THROWS_CODE(v.at("missing"), ErrorCode::Config);
}

TEST(json_parse_file_reports_missing_files) {
  CHECK_THROWS_CODE(json::parse_file("/nonexistent/profile.json"), ErrorCode::Config);
}
