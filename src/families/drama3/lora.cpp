#include "lora.h"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <stdexcept>
#include <utility>
#include <vector>

#include "error.h"
#include "graph.h"

namespace drama3 {

namespace {

constexpr const char * kExpectedSchemaV1 = "drama3-gguf-audio-decoder-lora-v1";
constexpr const char * kExpectedSchemaV2 = "drama3-gguf-lora-v2";

bool is_allowed_lora_tensor(const std::string & name, bool allow_backbone) {
    const auto has_suffix = [&](const std::initializer_list<const char *> & suffixes) {
        const size_t dot = name.rfind('.');
        if (dot == std::string::npos) return false;
        const std::string s = name.substr(dot + 1);
        for (const char * allowed : suffixes) {
            if (s == allowed) return true;
        }
        return false;
    };
    if (name.rfind("ad.shared.", 0) == 0 || name.rfind("ad.layer.", 0) == 0) {
        return has_suffix({"eh_proj", "attn_q", "attn_gate", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"});
    }
    if (allow_backbone && name.rfind("blk.", 0) == 0) {
        return has_suffix({"attn_q", "attn_gate", "attn_k", "attn_v", "attn_output", "ssm_in_qkv", "ssm_in_z", "ssm_out",
                           "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"});
    }
    return false;
}

// Minimal self-contained RFC 8259 JSON parser so `drama3` library needs no extra link deps.
struct JVal {
    enum class Kind { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool boolean = false;
    std::string text;
    std::vector<JVal> items;
    std::vector<std::pair<std::string, JVal>> members;

    const JVal * member(const std::string & key) const {
        if (kind != Kind::Object) return nullptr;
        for (const auto & kv : members) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
};

class JParser {
public:
    explicit JParser(const std::string & s) : s_(s) {}

    JVal parse() {
        skip_ws();
        JVal v = parse_value(0);
        skip_ws();
        if (i_ != s_.size()) throw std::invalid_argument("trailing characters in JSON");
        return v;
    }

private:
    void skip_ws() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\r' || s_[i_] == '\n')) i_++;
    }

    char peek() const { return i_ < s_.size() ? s_[i_] : '\0'; }

    std::string parse_string() {
        if (peek() != '"') throw std::invalid_argument("expected '\"'");
        i_++;
        std::string out;
        while (i_ < s_.size()) {
            char c = s_[i_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (i_ >= s_.size()) throw std::invalid_argument("truncated escape");
                char e = s_[i_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (i_ + 4 > s_.size()) throw std::invalid_argument("truncated \\u");
                        unsigned int cp = std::stoul(s_.substr(i_, 4), nullptr, 16);
                        i_ += 4;
                        if (cp < 0x80) {
                            out.push_back((char) cp);
                        } else if (cp < 0x800) {
                            out.push_back((char) (0xC0 | (cp >> 6)));
                            out.push_back((char) (0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back((char) (0xE0 | (cp >> 12)));
                            out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back((char) (0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: throw std::invalid_argument("unknown escape");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::invalid_argument("unterminated string");
    }

    JVal parse_value(int depth) {
        if (depth > 64) throw std::invalid_argument("JSON nesting too deep");
        skip_ws();
        char c = peek();
        if (c == '"') {
            JVal v;
            v.kind = JVal::Kind::String;
            v.text = parse_string();
            return v;
        }
        if (c == '{') {
            i_++;
            JVal v;
            v.kind = JVal::Kind::Object;
            skip_ws();
            if (peek() == '}') {
                i_++;
                return v;
            }
            while (true) {
                skip_ws();
                std::string k = parse_string();
                skip_ws();
                if (peek() != ':') throw std::invalid_argument("expected ':'");
                i_++;
                JVal val = parse_value(depth + 1);
                v.members.emplace_back(std::move(k), std::move(val));
                skip_ws();
                if (peek() == '}') {
                    i_++;
                    return v;
                }
                if (peek() != ',') throw std::invalid_argument("expected ',' or '}'");
                i_++;
            }
        }
        if (c == '[') {
            i_++;
            JVal v;
            v.kind = JVal::Kind::Array;
            skip_ws();
            if (peek() == ']') {
                i_++;
                return v;
            }
            while (true) {
                v.items.push_back(parse_value(depth + 1));
                skip_ws();
                if (peek() == ']') {
                    i_++;
                    return v;
                }
                if (peek() != ',') throw std::invalid_argument("expected ',' or ']'");
                i_++;
            }
        }
        if (s_.compare(i_, 4, "true") == 0) {
            i_ += 4;
            JVal v;
            v.kind = JVal::Kind::Bool;
            v.boolean = true;
            return v;
        }
        if (s_.compare(i_, 5, "false") == 0) {
            i_ += 5;
            JVal v;
            v.kind = JVal::Kind::Bool;
            v.boolean = false;
            return v;
        }
        if (s_.compare(i_, 4, "null") == 0) {
            i_ += 4;
            return JVal{};
        }
        if (c == '-' || std::isdigit((unsigned char) c)) {
            size_t start = i_;
            if (s_[i_] == '-') i_++;
            while (i_ < s_.size() && (std::isdigit((unsigned char) s_[i_]) || s_[i_] == '.' || s_[i_] == 'e' || s_[i_] == 'E' ||
                                      s_[i_] == '+' || s_[i_] == '-')) {
                i_++;
            }
            JVal v;
            v.kind = JVal::Kind::Number;
            v.text = s_.substr(start, i_ - start);
            return v;
        }
        throw std::invalid_argument("unexpected character in JSON");
    }

    const std::string & s_;
    size_t i_ = 0;
};

std::string require_str(const JVal & obj, const std::string & key, const std::string & where) {
    const JVal * m = obj.member(key);
    if (!m || m->kind != JVal::Kind::String) throw Error(Fault::File, where + ": missing string field " + key, "lora");
    return m->text;
}

int64_t require_i64(const JVal & obj, const std::string & key, const std::string & where) {
    const JVal * m = obj.member(key);
    if (!m || m->kind != JVal::Kind::Number) throw Error(Fault::File, where + ": missing integer field " + key, "lora");
    return std::stoll(m->text);
}

double require_f64(const JVal & obj, const std::string & key, const std::string & where) {
    const JVal * m = obj.member(key);
    if (!m || m->kind != JVal::Kind::Number) throw Error(Fault::File, where + ": missing number field " + key, "lora");
    return std::stod(m->text);
}

struct SafeTensorEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t begin = 0;
    uint64_t end = 0;
};

struct TargetSpec {
    std::string name;
    int64_t in_features = 0;
    int64_t out_features = 0;
};

}  // namespace

LoraAdapter::LoraAdapter(const std::string & adapter_dir, const ModelFile & model, ggml_backend_t backend) : dir_(adapter_dir) {
    const std::filesystem::path dir_path = std::filesystem::u8path(adapter_dir);
    const std::filesystem::path meta_path = dir_path / "adapter_meta.json";
    const std::filesystem::path weights_path = dir_path / "adapter_model.safetensors";

    std::ifstream mf(meta_path, std::ios::binary);
    if (!mf) throw Error(Fault::Io, "cannot open LoRA metadata: " + meta_path.u8string(), "lora");
    const std::string meta_text((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
    JVal meta;
    try {
        meta = JParser(meta_text).parse();
    } catch (const std::exception & e) {
        throw Error(Fault::File, meta_path.u8string() + ": invalid JSON: " + e.what(), "lora");
    }

    const std::string schema = require_str(meta, "schema_version", meta_path.u8string());
    const bool allow_backbone = (schema == kExpectedSchemaV2);
    if (schema != kExpectedSchemaV1 && schema != kExpectedSchemaV2) {
        throw Error(Fault::File,
                    "unsupported LoRA schema_version '" + schema + "'; expected '" + kExpectedSchemaV1 + "' or '" + kExpectedSchemaV2 + "'",
                    "lora");
    }
    const std::string codec_sha = require_str(meta, "codec_sha256", meta_path.u8string());
    const std::string model_codec = model.str("drama3.codec.sha256");
    if (codec_sha != model_codec) {
        throw Error(Fault::InvalidArgument, "LoRA codec_sha256 mismatch: adapter=" + codec_sha + " != model=" + model_codec, "lora");
    }
    const uint64_t base_bytes = (uint64_t) require_i64(meta, "base_gguf_bytes", meta_path.u8string());
    if (base_bytes != model.file_bytes()) {
        throw Error(Fault::InvalidArgument,
                    "LoRA base_gguf_bytes mismatch: adapter=" + std::to_string(base_bytes) +
                        " != model=" + std::to_string(model.file_bytes()),
                    "lora");
    }

    rank_ = (int) require_i64(meta, "rank", meta_path.u8string());
    alpha_ = (float) require_f64(meta, "alpha", meta_path.u8string());
    if (rank_ < 1 || !(alpha_ > 0.0f) || !std::isfinite(alpha_)) {
        throw Error(Fault::File, "invalid LoRA rank or alpha in " + meta_path.u8string(), "lora");
    }
    scale_ = alpha_ / (float) rank_;

    const JVal * targets_obj = meta.member("target_tensors");
    if (!targets_obj || targets_obj->kind != JVal::Kind::Object || targets_obj->members.empty()) {
        throw Error(Fault::File, "adapter_meta.json has no target_tensors", "lora");
    }

    std::vector<TargetSpec> specs;
    for (const auto & kv : targets_obj->members) {
        const std::string & name = kv.first;
        if (!is_allowed_lora_tensor(name, allow_backbone)) {
            throw Error(Fault::InvalidArgument,
                        "disallowed LoRA target tensor '" + name + "' for schema '" + schema + "'", "lora");
        }
        const int64_t in_f = require_i64(kv.second, "in_features", name);
        const int64_t out_f = require_i64(kv.second, "out_features", name);
        ggml_tensor * base = model.tensor(name);
        if (base->ne[0] != in_f || base->ne[1] != out_f) {
            throw Error(Fault::InvalidArgument,
                        "LoRA tensor '" + name + "' shape mismatch: model=[" + std::to_string(base->ne[0]) + "," +
                            std::to_string(base->ne[1]) + "] != adapter=[" + std::to_string(in_f) + "," + std::to_string(out_f) + "]",
                        "lora");
        }
        specs.push_back({name, in_f, out_f});
    }

    // Parse safetensors header
    std::ifstream wf(weights_path, std::ios::binary);
    if (!wf) throw Error(Fault::Io, "cannot open LoRA weights: " + weights_path.u8string(), "lora");
    uint64_t header_len = 0;
    wf.read((char *) &header_len, sizeof(header_len));
    if (!wf || header_len == 0 || header_len > 64 * 1024 * 1024) {
        throw Error(Fault::File, "invalid safetensors header length in " + weights_path.u8string(), "lora");
    }
    std::string header_json(header_len, '\0');
    wf.read(header_json.data(), (std::streamsize) header_len);
    if (!wf) throw Error(Fault::File, "truncated safetensors header in " + weights_path.u8string(), "lora");

    JVal st_header;
    try {
        st_header = JParser(header_json).parse();
    } catch (const std::exception & e) {
        throw Error(Fault::File, weights_path.u8string() + ": invalid safetensors JSON: " + e.what(), "lora");
    }

    std::unordered_map<std::string, SafeTensorEntry> st_entries;
    for (const auto & kv : st_header.members) {
        if (kv.first == "__metadata__") continue;
        SafeTensorEntry entry;
        entry.dtype = require_str(kv.second, "dtype", kv.first);
        const JVal * shape_v = kv.second.member("shape");
        const JVal * offs_v = kv.second.member("data_offsets");
        if (!shape_v || shape_v->kind != JVal::Kind::Array || !offs_v || offs_v->kind != JVal::Kind::Array || offs_v->items.size() != 2) {
            throw Error(Fault::File, "malformed safetensors entry for " + kv.first, "lora");
        }
        for (const JVal & d : shape_v->items) entry.shape.push_back(std::stoll(d.text));
        entry.begin = std::stoull(offs_v->items[0].text);
        entry.end = std::stoull(offs_v->items[1].text);
        st_entries.emplace(kv.first, std::move(entry));
    }

    // Allocate ggml context + backend buffer for all (A, B) F32 pairs
    const size_t ctx_bytes = ggml_tensor_overhead() * (specs.size() * 2 + 8);
    ggml_init_params params{ctx_bytes, nullptr, true};
    ctx_.reset(ggml_init(params));
    if (!ctx_) throw Error(Fault::OutOfMemory, "cannot allocate ggml context for LoRA adapter", "lora");

    for (const TargetSpec & spec : specs) {
        const std::string key_a = spec.name + ".lora_A";
        const std::string key_b = spec.name + ".lora_B";
        auto it_a = st_entries.find(key_a);
        auto it_b = st_entries.find(key_b);
        if (it_a == st_entries.end() || it_b == st_entries.end()) {
            throw Error(Fault::File, "missing lora_A or lora_B for " + spec.name + " in safetensors", "lora");
        }
        if (it_a->second.dtype != "F32" || it_b->second.dtype != "F32") {
            throw Error(Fault::File, "LoRA weights must be F32 for " + spec.name, "lora");
        }
        if (it_a->second.shape.size() != 2 || it_a->second.shape[0] != rank_ || it_a->second.shape[1] != spec.in_features) {
            throw Error(Fault::File, "lora_A shape mismatch for " + spec.name, "lora");
        }
        if (it_b->second.shape.size() != 2 || it_b->second.shape[0] != spec.out_features || it_b->second.shape[1] != rank_) {
            throw Error(Fault::File, "lora_B shape mismatch for " + spec.name, "lora");
        }
        // PyTorch row-major [rank, in] == ggml ne=[in, rank]; [out, rank] == ggml ne=[rank, out].
        ggml_tensor * ta = ggml_new_tensor_2d(ctx_.get(), GGML_TYPE_F32, spec.in_features, rank_);
        ggml_tensor * tb = ggml_new_tensor_2d(ctx_.get(), GGML_TYPE_F32, rank_, spec.out_features);
        ggml_set_name(ta, key_a.c_str());
        ggml_set_name(tb, key_b.c_str());
        pairs_.emplace(spec.name, Pair{ta, tb});
    }

    buffer_.reset(ggml_backend_alloc_ctx_tensors(ctx_.get(), backend));
    if (!buffer_) throw Error(Fault::OutOfMemory, "cannot allocate backend buffer for LoRA adapter", "lora");

    const uint64_t data_base = 8 + header_len;
    std::vector<uint8_t> scratch;
    for (const TargetSpec & spec : specs) {
        const Pair & p = pairs_.at(spec.name);
        const auto load_one = [&](const std::string & key, ggml_tensor * dst) {
            const SafeTensorEntry & e = st_entries.at(key);
            const size_t nbytes = (size_t) (e.end - e.begin);
            if (nbytes != ggml_nbytes(dst)) {
                throw Error(Fault::File, "byte size mismatch for " + key, "lora");
            }
            scratch.resize(nbytes);
            wf.seekg((std::streamoff) (data_base + e.begin), std::ios::beg);
            wf.read((char *) scratch.data(), (std::streamsize) nbytes);
            if (!wf) throw Error(Fault::Io, "failed reading tensor " + key, "lora");
            ggml_backend_tensor_set(dst, scratch.data(), 0, nbytes);
        };
        load_one(spec.name + ".lora_A", p.a);
        load_one(spec.name + ".lora_B", p.b);
    }
}

LoraAdapter::~LoraAdapter() = default;

const LoraAdapter::Pair * LoraAdapter::find(const std::string & tensor_name) const {
    auto it = pairs_.find(tensor_name);
    return it == pairs_.end() ? nullptr : &it->second;
}

ggml_tensor * LoraAdapter::apply_mul_mat(ggml_context * c, const std::string & tensor_name, ggml_tensor * w, ggml_tensor * x,
                                         bool f32_activations) const {
    ggml_tensor * y = f32_activations ? mul_mat_f32_activations(c, w, x) : mul_mat(c, w, x);
    const Pair * p = find(tensor_name);
    if (!p) return y;
    ggml_tensor * ax = mul_mat(c, p->a, x);
    ggml_tensor * bax = mul_mat(c, p->b, ax);
    return ggml_add(c, y, ggml_scale(c, bax, scale_));
}

}  // namespace drama3
