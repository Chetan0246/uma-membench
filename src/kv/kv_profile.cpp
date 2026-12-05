// KV workload profiles: JSON in, Spec out (and back again for --print-profile).

#include <sstream>

#include "json_lite.h"
#include "umembench/error.h"
#include "umembench/kv.h"

namespace umb::kv {
namespace {

std::uint64_t parse_size_or_number(const json::Value& value, const std::string& path) {
  if (value.is_number()) return value.as_uint(path);
  if (value.is_string()) return parse_size(value.text, path);
  throw Error(ErrorCode::Config, "JSON: '" + path + "' must be a number of bytes or a size string");
}

const json::Value& section(const json::Value& doc, const std::string& name, bool& present) {
  if (doc.has(name)) {
    present = true;
    return doc.at(name);
  }
  present = false;
  return doc;
}

}  // namespace

Spec load_profile_json(const std::string& path) {
  const json::Value doc = json::parse_file(path);
  if (!doc.is_object()) throw Error(ErrorCode::Config, "JSON profile must be an object: " + path);

  Spec spec;
  spec.label = path;
  std::string where = "profile " + path;

  const json::Value* geometry = nullptr;
  const json::Value* workload = nullptr;
  const json::Value* run = nullptr;
  bool present = false;
  if (doc.has("geometry")) {
    geometry = &section(doc, "geometry", present);
    if (!geometry->is_object()) throw Error(ErrorCode::Config, "JSON: 'geometry' must be an object");
  }
  if (doc.has("workload")) {
    workload = &section(doc, "workload", present);
    if (!workload->is_object()) throw Error(ErrorCode::Config, "JSON: 'workload' must be an object");
  }
  if (doc.has("run")) {
    run = &section(doc, "run", present);
    if (!run->is_object()) throw Error(ErrorCode::Config, "JSON: 'run' must be an object");
  }
  if (geometry == nullptr && workload == nullptr && run == nullptr) {
    throw Error(ErrorCode::Config,
                "JSON profile needs at least one of 'geometry', 'workload', 'run': " + path);
  }

  if (doc.has("name")) spec.label = doc.at("name").as_string("name");

  if (geometry != nullptr) {
    const json::Value& g = *geometry;
    if (g.has("tokens")) spec.geometry.tokens = g.at("tokens").as_uint("geometry.tokens");
    if (g.has("layers")) spec.geometry.layers = static_cast<std::uint32_t>(
        g.at("layers").as_uint("geometry.layers"));
    if (g.has("kv_heads")) spec.geometry.kv_heads = static_cast<std::uint32_t>(
        g.at("kv_heads").as_uint("geometry.kv_heads"));
    if (g.has("head_dim")) spec.geometry.head_dim = static_cast<std::uint32_t>(
        g.at("head_dim").as_uint("geometry.head_dim"));
    if (g.has("block_tokens")) spec.geometry.block_tokens = static_cast<std::uint32_t>(
        g.at("block_tokens").as_uint("geometry.block_tokens"));
    if (g.has("dtype")) {
      const std::string dtype = g.at("dtype").as_string("geometry.dtype");
      if (!parse_dtype(dtype, spec.geometry.dtype)) {
        throw Error(ErrorCode::Config,
                    "JSON: unknown geometry.dtype '" + dtype + "' (supported: fp32, fp16 — see "
                    "docs/kv_workload_model.md §3)");
      }
    }
  }

  if (workload != nullptr) {
    const json::Value& w = *workload;
    if (w.has("op")) {
      const std::string op = w.at("op").as_string("workload.op");
      if (!parse_op(op, spec.op)) {
        throw Error(ErrorCode::Config,
                    "JSON: unknown workload.op '" + op +
                        "' (scan, scoring, topk, gather, compact, quant, metadata)");
      }
    }
    if (w.has("access")) {
      const std::string access = w.at("access").as_string("workload.access");
      if (!parse_access(access, spec.access)) {
        throw Error(ErrorCode::Config,
                    "JSON: unknown workload.access '" + access +
                        "' (sequential, strided, random)");
      }
    }
    if (w.has("stride_blocks")) {
      spec.stride_blocks =
          static_cast<std::uint32_t>(w.at("stride_blocks").as_uint("workload.stride_blocks"));
    }
    if (w.has("selection_ratio")) {
      spec.selection_ratio = w.at("selection_ratio").as_number("workload.selection_ratio");
    }
    if (w.has("selected_blocks")) {
      spec.selected_blocks = w.at("selected_blocks").as_uint("workload.selected_blocks");
    }
  }

  if (run != nullptr) {
    const json::Value& r = *run;
    if (r.has("threads")) spec.threads = static_cast<int>(r.at("threads").as_uint("run.threads"));
    if (r.has("warmup")) spec.warmup = static_cast<int>(r.at("warmup").as_uint("run.warmup"));
    if (r.has("repetitions")) {
      spec.repetitions = static_cast<int>(r.at("repetitions").as_uint("run.repetitions"));
    }
    if (r.has("seed")) spec.seed = r.at("seed").as_uint("run.seed");
    if (r.has("max_size")) spec.max_size_bytes = parse_size_or_number(r.at("max_size"), "run.max_size");
    if (r.has("validate")) spec.validate = r.at("validate").as_bool("run.validate");
    if (r.has("fp16_conv")) {
      const std::string conv = r.at("fp16_conv").as_string("run.fp16_conv");
      if (!parse_fp16_conv(conv, spec.fp16_conv)) {
        throw Error(ErrorCode::Config,
                    "JSON: unknown run.fp16_conv '" + conv + "' (auto, f16c or scalar)");
      }
    }
  }

  validate(spec, where);
  return spec;
}

std::string spec_to_json(const Spec& spec) {
  const Geometry& g = spec.geometry;
  std::ostringstream os;
  os << "{\n";
  os << "  \"name\": \"" << json::escape(spec.label) << "\",\n";
  os << "  \"geometry\": {\n";
  os << "    \"tokens\": " << g.tokens << ",\n";
  os << "    \"layers\": " << g.layers << ",\n";
  os << "    \"kv_heads\": " << g.kv_heads << ",\n";
  os << "    \"head_dim\": " << g.head_dim << ",\n";
  os << "    \"dtype\": \"" << to_string(g.dtype) << "\",\n";
  os << "    \"block_tokens\": " << g.block_tokens << "\n";
  os << "  },\n";
  os << "  \"workload\": {\n";
  os << "    \"op\": \"" << cli_name(spec.op) << "\",\n";
  os << "    \"access\": \"" << to_string(spec.access) << "\",\n";
  os << "    \"stride_blocks\": " << spec.stride_blocks << ",\n";
  os << "    \"selection_ratio\": " << spec.selection_ratio << ",\n";
  os << "    \"selected_blocks\": " << spec.selected_blocks << "\n";
  os << "  },\n";
  os << "  \"run\": {\n";
  os << "    \"threads\": " << spec.threads << ",\n";
  os << "    \"warmup\": " << spec.warmup << ",\n";
  os << "    \"repetitions\": " << spec.repetitions << ",\n";
  os << "    \"seed\": " << spec.seed << ",\n";
  os << "    \"max_size\": " << spec.max_size_bytes << ",\n";
  os << "    \"validate\": " << (spec.validate ? "true" : "false") << ",\n";
  os << "    \"fp16_conv\": \"" << to_string(spec.fp16_conv) << "\"\n";
  os << "  },\n";
  os << "  \"derived\": {\n";
  os << "    \"blocks\": " << g.blocks() << ",\n";
  os << "    \"blocks_per_layer\": " << g.blocks_per_layer() << ",\n";
  os << "    \"elements_per_block\": " << g.elements_per_block() << ",\n";
  os << "    \"block_bytes\": " << g.block_bytes() << ",\n";
  os << "    \"pool_bytes\": " << g.pool_bytes() << ",\n";
  os << "    \"metadata_bytes\": " << g.metadata_bytes() << ",\n";
  os << "    \"selected_blocks_resolved\": " << spec.selected() << ",\n";
  os << "    \"required_bytes\": " << spec.required_bytes() << "\n";
  os << "  }\n";
  os << "}\n";
  return os.str();
}

}  // namespace umb::kv
