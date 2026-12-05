// Small helpers shared by the integration tests: they read the artefacts the same
// way an external consumer would, so a schema break shows up as a test failure.

#pragma once

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace umbtest {

namespace fs = std::filesystem;

inline std::string read_text(const fs::path& path) {
  std::ifstream in(path);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

inline std::size_t count_lines(const std::string& text) {
  std::size_t n = 0;
  for (char c : text) {
    if (c == '\n') ++n;
  }
  return n;
}

inline std::vector<std::string> split_csv_line(const std::string& line) {
  std::vector<std::string> fields;
  std::string field;
  for (char c : line) {
    if (c == ',') {
      fields.push_back(field);
      field.clear();
    } else {
      field.push_back(c);
    }
  }
  fields.push_back(field);
  return fields;
}

struct RawRow {
  std::string phase;
  std::string metric;
  std::string unit;
  int run_index = 0;
  int thread_id = -1;
  double value = 0.0;
};

/// Reads raw.csv by header name (not by column position) and keeps the fields the
/// tests care about.
inline std::vector<RawRow> read_raw(const fs::path& path) {
  std::ifstream in(path);
  std::vector<RawRow> rows;
  std::string header_line;
  if (!std::getline(in, header_line)) return rows;
  const std::vector<std::string> header = split_csv_line(header_line);

  auto index_of = [&header](const std::string& name) {
    for (std::size_t i = 0; i < header.size(); ++i) {
      if (header[i] == name) return static_cast<int>(i);
    }
    return -1;
  };
  const int i_phase = index_of("phase");
  const int i_metric = index_of("metric");
  const int i_unit = index_of("unit");
  const int i_run = index_of("run_index");
  const int i_thread = index_of("thread_id");
  const int i_value = index_of("value");
  if (i_phase < 0 || i_metric < 0 || i_value < 0) return rows;

  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    const std::vector<std::string> f = split_csv_line(line);
    RawRow row;
    row.phase = (i_phase < static_cast<int>(f.size())) ? f[static_cast<std::size_t>(i_phase)] : "";
    row.metric = (i_metric < static_cast<int>(f.size())) ? f[static_cast<std::size_t>(i_metric)] : "";
    row.unit = (i_unit < static_cast<int>(f.size())) ? f[static_cast<std::size_t>(i_unit)] : "";
    row.run_index = (i_run >= 0 && i_run < static_cast<int>(f.size()))
                        ? std::stoi(f[static_cast<std::size_t>(i_run)])
                        : 0;
    row.thread_id = (i_thread >= 0 && i_thread < static_cast<int>(f.size()))
                        ? std::stoi(f[static_cast<std::size_t>(i_thread)])
                        : -1;
    row.value = (i_value < static_cast<int>(f.size())) ? std::stod(f[static_cast<std::size_t>(i_value)])
                                                      : 0.0;
    rows.push_back(row);
  }
  return rows;
}

inline fs::path only_experiment_dir(const fs::path& root) {
  for (const auto& entry : fs::directory_iterator(root)) {
    if (entry.is_directory()) return entry.path();
  }
  return {};
}

}  // namespace umbtest
