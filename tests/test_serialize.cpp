#include <cmath>
#include <sstream>
#include <string>

#include "test_framework.h"
#include "umembench/serialize.h"
#include "umembench/types.h"

using namespace umb;

namespace {
std::size_t count_char(const std::string& s, char c) {
  std::size_t n = 0;
  for (char ch : s) {
    if (ch == c) ++n;
  }
  return n;
}
}  // namespace

TEST(json_writer_escapes_and_balances) {
  std::ostringstream os;
  JsonWriter j(os);
  j.begin_object();
  j.field_str("quote", "a\"b");
  j.field_str("newline", "a\nb");
  j.field_str("control", std::string("x\x01y"));
  j.field_int("negative", -7);
  j.field_bool("flag", true);
  j.field_num("not_a_number", std::nan(""));
  j.begin_array("items");
  j.element_uint(1);
  j.element_str("two");
  j.end_array();
  j.begin_object("nested");
  j.field_uint("empty_object_bytes", 0);
  j.end_object();
  j.end_object();

  const std::string s = os.str();
  CHECK(s.find("a\\\"b") != std::string::npos);
  CHECK(s.find("a\\nb") != std::string::npos);
  CHECK(s.find("\\u0001") != std::string::npos);
  CHECK(s.find("\"not_a_number\": null") != std::string::npos);  // NaN is not valid JSON
  CHECK(s.find("\"negative\": -7") != std::string::npos);
  CHECK(s.front() == '{');
  CHECK(s.find_last_of('}') == s.find_last_not_of(" \n"));
  CHECK(count_char(s, '{') == count_char(s, '}'));
  CHECK(count_char(s, '[') == count_char(s, ']'));
}

TEST(metrics_of_lists_distinct_metric_unit_pairs) {
  RunOutcome outcome;
  RunRecord a;
  a.metrics = {Measurement{"bandwidth_gbps", 1.0, "GB/s"}, Measurement{"elapsed_ms", 2.0, "ms"}};
  RunRecord b = a;
  b.run_index = 1;
  outcome.records = {a, b};
  const auto metrics = metrics_of(outcome);
  CHECK(metrics.size() == 2);
  CHECK(metrics[0].first == "bandwidth_gbps");
  CHECK(metrics[0].second == "GB/s");
}

TEST(enum_round_trips) {
  Backend b{};
  CHECK(parse_backend("cpu", b) && b == Backend::Cpu);
  CHECK(parse_backend("vulkan", b) && b == Backend::Vulkan);
  CHECK(!parse_backend("cuda", b));
  Workload w{};
  CHECK(parse_workload("pointer-chase", w) && w == Workload::PointerChase);
  CHECK(parse_workload("latency_chase", w) && w == Workload::PointerChase);
  CHECK(parse_workload("stream_read", w) && w == Workload::StridedRead);
  Pattern p{};
  CHECK(parse_pattern("stride", p) && p == Pattern::Stride);
  CHECK(to_string(Workload::SequentialWrite) == "sequential_write");
  CHECK(cli_name(Workload::SequentialWrite) == "sequential-write");
}
