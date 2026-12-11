// Bridge CLI for Drama 3 GGUF LoRA training (backbone suffix + audio decoder) and verification.
// Subcommands:
//   encode-wav <model.gguf> <wav_path> <out_codes.npy> [device]
//   prompt-rows <model.gguf> <prompt_json> <out_rows.npy>
//   extract-hidden <model.gguf> <frames_i32.npy> <out_hidden.npy> [device]
//                  [--experts-on-cpu] [--split-layer <K>] [--dump-ad-ref <dir>] [--lora <adapter_dir>]
//   prepare-batch <model.gguf> <batch_spec.json> [device] [--experts-on-cpu]

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "args.h"
#include "backend.h"
#include "drama3/audio-decoder.h"
#include "drama3/codec.h"
#include "drama3/layout.h"
#include "drama3/lora.h"
#include "drama3/placement.h"
#include "drama3/prompt.h"
#include "drama3/text-model.h"
#include "expert-placement.h"
#include "ggml-alloc.h"
#include "graph.h"
#include "json-reader.h"
#include "npy.h"
#include "resample.h"
#include "wav.h"

namespace {

template <typename T>
void write_npy(const std::string & path, const std::vector<T> & data, const std::vector<int64_t> & shape,
               const char * descr) {
    int64_t total = 1;
    for (int64_t d : shape) total *= d;
    if ((int64_t) data.size() != total) {
        throw std::runtime_error("write_npy: data size mismatch for " + path);
    }
    std::string shape_str = "(";
    for (size_t i = 0; i < shape.size(); ++i) {
        shape_str += std::to_string(shape[i]);
        if (shape.size() == 1 || i + 1 < shape.size()) shape_str += ", ";
    }
    shape_str += ")";
    std::string dict = "{'descr': '" + std::string(descr) + "', 'fortran_order': False, 'shape': " + shape_str + ", }";
    const size_t preamble = 10;
    size_t pad = 64 - ((preamble + dict.size() + 1) % 64);
    if (pad == 64) pad = 0;
    dict.append(pad, ' ');
    dict.push_back('\n');

    const std::filesystem::path out_path = std::filesystem::u8path(path);
    if (out_path.has_parent_path()) std::filesystem::create_directories(out_path.parent_path());
    std::ofstream f(out_path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open for write: " + path);
    const char magic[8] = {'\x93', 'N', 'U', 'M', 'P', 'Y', '\x01', '\x00'};
    f.write(magic, 8);
    const uint16_t hlen = (uint16_t) dict.size();
    f.write((const char *) &hlen, 2);
    f.write(dict.data(), (std::streamsize) dict.size());
    if (!data.empty()) {
        f.write((const char *) data.data(), (std::streamsize) (data.size() * sizeof(T)));
    }
    if (!f) throw std::runtime_error("failed writing: " + path);
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back((char) c); break;
        }
    }
    return out;
}

std::string read_text_file(const std::string & path) {
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

bool layer_in_range(const std::string & name, int first, int last) {
    if (name.rfind("blk.", 0) != 0) return false;
    const int l = layer_of(name);
    return l >= first && l < last;
}

const JsonValue * require_member(const JsonValue & obj, const std::string & key) {
    if (obj.kind != JsonValue::Kind::Object) throw std::runtime_error("expected JSON object");
    const JsonValue * m = obj.member(key);
    if (!m) throw std::runtime_error("missing JSON key: " + key);
    return m;
}

std::string require_str_member(const JsonValue & obj, const std::string & key) {
    const JsonValue * m = require_member(obj, key);
    if (m->kind != JsonValue::Kind::String) throw std::runtime_error("expected string for key: " + key);
    return m->text;
}

bool opt_bool_member(const JsonValue & obj, const std::string & key, bool fallback) {
    const JsonValue * m = obj.member(key);
    if (!m || m->kind != JsonValue::Kind::Bool) return fallback;
    return m->boolean;
}

int64_t opt_i64_member(const JsonValue & obj, const std::string & key, int64_t fallback) {
    const JsonValue * m = obj.member(key);
    if (!m || m->kind != JsonValue::Kind::Number) return fallback;
    return std::stoll(m->text);
}

std::vector<drama3::Utterance> parse_utterances(const JsonValue & arr) {
    std::vector<drama3::Utterance> out;
    if (arr.kind != JsonValue::Kind::Array) return out;
    for (const JsonValue & item : arr.items) {
        drama3::Utterance u;
        u.text = require_str_member(item, "text");
        if (const JsonValue * codes = item.member("codes_npy")) {
            if (codes->kind != JsonValue::Kind::String) throw std::runtime_error("codes_npy must be a string");
            const Npy npy = read_npy(codes->text);
            if (npy.shape.size() != 2) throw std::runtime_error("codes_npy must be 2D [codebooks, frames]");
            u.codes = npy.i32;
            u.frames = npy.shape[1];
        }
        out.push_back(std::move(u));
    }
    return out;
}

int cmd_encode_wav(const std::vector<std::string> & args) {
    if (args.size() < 5) {
        std::fprintf(stderr, "usage: %s encode-wav <model.gguf> <wav_path> <out_codes.npy> [device]\n", args[0].c_str());
        return 2;
    }
    const std::string & model_path = args[2];
    const std::string & wav_path = args[3];
    const std::string & out_path = args[4];
    const std::string device = args.size() > 5 ? args[5] : "";

    ggml_backend_t backend = init_backend(device);
    const ModelFile model(model_path, backend, drama3::model_layout,
                          [](const std::string & name) { return name.rfind("codec.", 0) == 0; });
    drama3::Codec codec(model, backend);

    const Wav wav = read_wav(wav_path);
    const Resampler resample(wav.sample_rate, codec.sample_rate(), ResampleFilter::Hann);
    const std::vector<float> audio = resample(wav.mono());
    const std::vector<int32_t> codes = codec.encode(audio);
    const int64_t codebooks = codec.codebooks();
    const int64_t frames = codebooks > 0 ? (int64_t) codes.size() / codebooks : 0;
    write_npy(out_path, codes, {codebooks, frames}, "<i4");

    std::printf(
        "{\"ok\":true,\"codebooks\":%lld,\"frames\":%lld,\"sample_rate\":%d,\"hop\":%d,\"codec_sha256\":\"%s\",\"backend\":\"%s\"}\n",
        (long long) codebooks, (long long) frames, codec.sample_rate(), codec.hop(),
        json_escape(model.str("drama3.codec.sha256")).c_str(), json_escape(ggml_backend_name(backend)).c_str());
    return 0;
}

int cmd_prompt_rows(const std::vector<std::string> & args) {
    if (args.size() < 5) {
        std::fprintf(stderr, "usage: %s prompt-rows <model.gguf> <prompt_json> <out_rows.npy>\n", args[0].c_str());
        return 2;
    }
    const std::string & model_path = args[2];
    const std::string & json_path = args[3];
    const std::string & out_path = args[4];

    const ModelFile model(model_path, drama3::model_layout);
    const drama3::Prompt prompt(model);
    const JsonValue spec = parse_json(read_text_file(json_path));
    const std::string text = require_str_member(spec, "text");
    const JsonValue * refs_v = spec.member("references");
    const JsonValue * hist_v = spec.member("history");
    const std::vector<drama3::Utterance> refs = refs_v ? parse_utterances(*refs_v) : std::vector<drama3::Utterance>{};
    const std::vector<drama3::Utterance> hist = hist_v ? parse_utterances(*hist_v) : std::vector<drama3::Utterance>{};
    const std::vector<int32_t> rows = prompt.rows(text, refs, hist);
    const int64_t width = prompt.width();
    const int64_t n_rows = (int64_t) rows.size() / width;
    write_npy(out_path, rows, {n_rows, width}, "<i4");

    std::printf(
        "{\"ok\":true,\"rows\":%lld,\"width\":%lld,\"semantic_start\":%u,\"semantic_end\":%u,\"eos_token_id\":%u}\n",
        (long long) n_rows, (long long) width, model.u32("drama3.semantic_start_token_id"),
        model.u32("drama3.semantic_end_token_id"), model.u32("drama3.eos_token_id"));
    return 0;
}

int cmd_extract_hidden(const std::vector<std::string> & args) {
    if (args.size() < 5) {
        std::fprintf(stderr,
                     "usage: %s extract-hidden <model.gguf> <frames_i32.npy> <out_hidden.npy> [device] "
                     "[--experts-on-cpu] [--split-layer <K>] [--dump-ad-ref <dir>] [--lora <adapter_dir>]\n",
                     args[0].c_str());
        return 2;
    }
    const std::string & model_path = args[2];
    const std::string & frames_path = args[3];
    const std::string & out_hidden_path = args[4];
    std::string device;
    bool experts_on_cpu = false;
    int split_layer = -1;
    std::string dump_ad_ref_dir;
    std::string lora_dir;

    for (size_t i = 5; i < args.size(); ++i) {
        if (args[i] == "--experts-on-cpu") {
            experts_on_cpu = true;
        } else if (args[i] == "--split-layer" && i + 1 < args.size()) {
            split_layer = std::stoi(args[++i]);
        } else if (args[i] == "--dump-ad-ref" && i + 1 < args.size()) {
            dump_ad_ref_dir = args[++i];
        } else if (args[i] == "--lora" && i + 1 < args.size()) {
            lora_dir = args[++i];
        } else if (device.empty() && args[i].rfind("--", 0) != 0) {
            device = args[i];
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", args[i].c_str());
            return 2;
        }
    }

    const Npy frames = read_npy(frames_path);
    if (frames.shape.size() != 2 || frames.i32.empty()) {
        throw std::runtime_error("frames_i32.npy must be a non-empty 2D int32 array [rows, 1+codebooks]");
    }
    const int64_t n_frames = frames.shape[0];
    const int64_t width = frames.shape[1];

    ggml_backend_t backend = init_backend(device);
    const bool want_ref = !dump_ad_ref_dir.empty();
    const ModelFile meta(model_path, drama3::model_layout);
    const int total_layers = meta.count("drama3.text.num_hidden_layers");
    if (split_layer < 0) split_layer = total_layers;
    if (split_layer < 0 || split_layer > total_layers) {
        throw std::runtime_error("--split-layer must be between 0 and " + std::to_string(total_layers));
    }

    const int load_last_layer = want_ref ? total_layers : split_layer;
    const auto loads_fn = [&](const std::string & name) -> bool {
        if (name == "token_embd" || name == "ad.codebook_embd") return true;
        if (name == "output_norm") return load_last_layer == total_layers;
        if (name == "output") return want_ref;
        if (name.rfind("blk.", 0) == 0) return layer_in_range(name, 0, load_last_layer);
        if (want_ref && name.rfind("ad.", 0) == 0) return true;
        return false;
    };

    const int threads = 0;
    std::unique_ptr<ExpertPlacement> placement;
    ggml_backend_t cpu = nullptr;
    if (!ggml_backend_is_cpu(backend) && experts_on_cpu) {
        placement = std::make_unique<ExpertPlacement>(
            meta, total_layers, drama3::working_bytes(meta), backend, threads, "Drama 3", loads_fn);
        placement->allow(true);
        cpu = placement->cpu();
    }

    const auto place_fn = [&](const std::string & name) -> ggml_backend_t {
        if (!loads_fn(name)) return nullptr;
        if (placement) return placement->place(name, backend);
        return backend;
    };

    const ModelFile model(model_path, drama3::model_layout, place_fn);
    std::unique_ptr<drama3::LoraAdapter> lora;
    if (!lora_dir.empty()) {
        lora = std::make_unique<drama3::LoraAdapter>(lora_dir, model, backend);
    }

    std::vector<float> hidden;
    std::vector<float> h_prefix;
    int64_t hidden_dim = model.size("drama3.text.hidden_size");

    if (want_ref && split_layer > 0 && split_layer < total_layers) {
        drama3::TextModel prefix_model(model, backend, 0, split_layer, cpu);
        prefix_model.start(n_frames);
        const std::vector<float> emb = prefix_model.embed(frames.i32, n_frames);
        h_prefix = prefix_model.run(emb, n_frames);
        write_npy(dump_ad_ref_dir + "/h_prefix.npy", h_prefix, {n_frames, hidden_dim}, "<f4");

        drama3::TextModel suffix_model(model, backend, split_layer, total_layers, cpu);
        if (lora) suffix_model.set_lora(lora.get());
        suffix_model.start(n_frames);
        hidden = suffix_model.run(h_prefix, n_frames);
    } else if (split_layer == 0 && !want_ref) {
        drama3::TextModel emb_model(model, backend, 0, 1, cpu);
        hidden = emb_model.embed(frames.i32, n_frames);
    } else {
        drama3::TextModel text(model, backend, 0, want_ref ? total_layers : split_layer, cpu);
        if (lora && want_ref) text.set_lora(lora.get());
        text.start(n_frames);
        const std::vector<float> emb = text.embed(frames.i32, n_frames);
        hidden = text.run(emb, n_frames);
        if (want_ref && split_layer == 0) {
            write_npy(dump_ad_ref_dir + "/h_prefix.npy", emb, {n_frames, hidden_dim}, "<f4");
        } else if (want_ref && split_layer == total_layers) {
            write_npy(dump_ad_ref_dir + "/h_prefix.npy", hidden, {n_frames, hidden_dim}, "<f4");
        }
    }

    write_npy(out_hidden_path, hidden, {n_frames, hidden_dim}, "<f4");

    int64_t ad_layers_dumped = 0;
    int64_t ad_rows_dumped = 0;
    if (want_ref) {
        if (n_frames < 2) throw std::runtime_error("--dump-ad-ref requires at least 2 rows");
        write_npy(dump_ad_ref_dir + "/h_final.npy", hidden, {n_frames, hidden_dim}, "<f4");

        // Dump backbone output head logits [n_frames, 4097]
        {
            ggml_gallocr_t out_allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            Graph g;
            ggml_tensor * hx = g.input(hidden, hidden_dim, n_frames);
            ggml_tensor * main_logits = mul_mat(g.ctx(), model.tensor("output"), hx);
            g.output(main_logits);
            g.compute(backend, out_allocr);
            const std::vector<float> m_out = Graph::read(main_logits);
            const int64_t out_vocab = model.tensor("output")->ne[1];
            write_npy(dump_ad_ref_dir + "/main_logits.npy", m_out, {n_frames, out_vocab}, "<f4");
            ggml_gallocr_free(out_allocr);
        }

        drama3::AudioDecoder decoder(model, backend);
        if (lora) decoder.set_lora(lora.get());
        const int64_t ad_rows = n_frames - 1;
        decoder.start(ad_rows);
        std::vector<float> h_in(hidden.begin(), hidden.begin() + ad_rows * hidden_dim);
        std::vector<std::vector<float>> layer_outs;
        decoder.prefill(h_in, frames.i32, ad_rows, &layer_outs);

        const int layers = decoder.layers();
        const int dim = decoder.dim();
        const int codebooks = decoder.codebooks();
        const int shared = layers - (codebooks - 1);
        const int vocab = model.size("drama3.audio_decoder.vocab_size");

        std::vector<float> flat_layers;
        flat_layers.reserve((size_t) layers * (size_t) ad_rows * (size_t) dim);
        for (int l = 0; l < layers; ++l) {
            flat_layers.insert(flat_layers.end(), layer_outs[(size_t) l].begin(), layer_outs[(size_t) l].end());
        }
        write_npy(dump_ad_ref_dir + "/ad_layers.npy", flat_layers, {layers, ad_rows, dim}, "<f4");

        ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        std::vector<float> flat_logits;
        flat_logits.reserve((size_t) (codebooks - 1) * (size_t) ad_rows * (size_t) vocab);
        for (int b = 0; b + 1 < codebooks; ++b) {
            Graph g;
            ggml_tensor * x = g.input(layer_outs[(size_t) (shared + b)], dim, ad_rows);
            ggml_tensor * logits = mul_mat(g.ctx(), model.tensor("ad.head." + std::to_string(b)), x);
            g.output(logits);
            g.compute(backend, allocr);
            const std::vector<float> out = Graph::read(logits);
            flat_logits.insert(flat_logits.end(), out.begin(), out.end());
        }
        ggml_gallocr_free(allocr);
        write_npy(dump_ad_ref_dir + "/ad_logits.npy", flat_logits, {codebooks - 1, ad_rows, vocab}, "<f4");
        ad_layers_dumped = layers;
        ad_rows_dumped = ad_rows;
    }

    std::printf(
        "{\"ok\":true,\"rows\":%lld,\"width\":%lld,\"hidden_dim\":%lld,\"split_layer\":%d,\"ad_layers_dumped\":%lld,\"ad_rows_dumped\":%lld,\"lora_loaded\":%s,\"backend\":\"%s\"}\n",
        (long long) n_frames, (long long) width, (long long) hidden_dim, split_layer, (long long) ad_layers_dumped,
        (long long) ad_rows_dumped, lora ? "true" : "false", json_escape(ggml_backend_name(backend)).c_str());
    return 0;
}

struct BatchItem {
    std::string id;
    std::string wav_path;
    std::string text;
    std::string codes_out;
    std::string frames_out;
    std::string hidden_out;
    int64_t max_seq_len = 1024;
    bool need_encode = true;
    bool need_hidden = true;
    int64_t prompt_rows = 0;
    int64_t num_rows = 0;
    int64_t audio_frames = 0;
};

int cmd_prepare_batch(const std::vector<std::string> & args) {
    if (args.size() < 4) {
        std::fprintf(stderr, "usage: %s prepare-batch <model.gguf> <batch_spec.json> [device] [--experts-on-cpu]\n",
                     args[0].c_str());
        return 2;
    }
    const std::string & model_path = args[2];
    const std::string & spec_path = args[3];
    std::string device;
    bool experts_on_cpu = false;
    for (size_t i = 4; i < args.size(); ++i) {
        if (args[i] == "--experts-on-cpu") {
            experts_on_cpu = true;
        } else if (device.empty() && args[i].rfind("--", 0) != 0) {
            device = args[i];
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", args[i].c_str());
            return 2;
        }
    }

    const JsonValue spec = parse_json(read_text_file(spec_path));
    const JsonValue * items_v = require_member(spec, "items");
    if (items_v->kind != JsonValue::Kind::Array) {
        throw std::runtime_error("batch_spec.items must be a JSON array");
    }

    const ModelFile meta(model_path, drama3::model_layout);
    const int total_layers = meta.count("drama3.text.num_hidden_layers");
    const int split_layer = (int) opt_i64_member(spec, "split_layer", total_layers);
    if (split_layer < 0 || split_layer > total_layers) {
        throw std::runtime_error("split_layer must be in [0, " + std::to_string(total_layers) + "]");
    }

    std::vector<BatchItem> items;
    items.reserve(items_v->items.size());
    bool any_encode = false;
    bool any_hidden = false;
    for (const JsonValue & it : items_v->items) {
        BatchItem b;
        b.id = require_str_member(it, "id");
        b.wav_path = require_str_member(it, "wav_path");
        b.text = require_str_member(it, "text");
        b.codes_out = require_str_member(it, "codes_out");
        b.frames_out = require_str_member(it, "frames_out");
        b.hidden_out = require_str_member(it, "hidden_out");
        b.max_seq_len = opt_i64_member(it, "max_seq_len", 1024);
        b.need_encode = opt_bool_member(it, "need_encode", true);
        b.need_hidden = opt_bool_member(it, "need_hidden", true);
        if (b.need_encode) any_encode = true;
        if (b.need_hidden) any_hidden = true;
        items.push_back(std::move(b));
    }

    ggml_backend_t backend = init_backend(device);
    const std::string backend_name = ggml_backend_name(backend);

    // Phase 1: Single-load batch WAV -> 10-codebook encoding
    if (any_encode) {
        const ModelFile codec_model(model_path, backend, drama3::model_layout,
                                    [](const std::string & name) { return name.rfind("codec.", 0) == 0; });
        drama3::Codec codec(codec_model, backend);
        size_t done = 0;
        size_t total = 0;
        for (const auto & it : items) {
            if (it.need_encode) total++;
        }
        for (auto & it : items) {
            if (!it.need_encode) continue;
            const Wav wav = read_wav(it.wav_path);
            const Resampler resample(wav.sample_rate, codec.sample_rate(), ResampleFilter::Hann);
            const std::vector<float> audio = resample(wav.mono());
            const std::vector<int32_t> codes = codec.encode(audio);
            const int64_t codebooks = codec.codebooks();
            const int64_t frames = codebooks > 0 ? (int64_t) codes.size() / codebooks : 0;
            write_npy(it.codes_out, codes, {codebooks, frames}, "<i4");
            done++;
            std::fprintf(stderr, "[bridge] codec encode %zu/%zu: %s (%lld frames)\n",
                         done, total, it.id.c_str(), (long long) frames);
            std::fflush(stderr);
        }
    }

    // Phase 2: Build exact prompt + audio + EOS frame matrices in one shot
    {
        const drama3::Prompt prompt(meta);
        const int64_t width = prompt.width();
        const int64_t codebooks = width - 1;
        const int32_t semantic_start = (int32_t) meta.u32("drama3.semantic_start_token_id");
        const int32_t eos_id = (int32_t) meta.u32("drama3.eos_token_id");

        for (auto & it : items) {
            const Npy codes_npy = read_npy(it.codes_out);
            if (codes_npy.shape.size() != 2 || codes_npy.shape[0] != codebooks || codes_npy.shape[1] < 1) {
                throw std::runtime_error("unexpected codes shape for " + it.id);
            }
            const int64_t n_audio = codes_npy.shape[1];
            const std::vector<int32_t> p_rows = prompt.rows(it.text, {}, {});
            const int64_t n_prompt = (int64_t) p_rows.size() / width;

            int64_t total_rows = n_prompt + n_audio + 1;
            int64_t kept_audio = n_audio;
            bool include_eos = true;
            if (total_rows > it.max_seq_len) {
                if (n_prompt + 3 > it.max_seq_len) {
                    throw std::runtime_error("prompt length exceeds max_seq_len for " + it.id);
                }
                total_rows = it.max_seq_len;
                kept_audio = std::min(n_audio, total_rows - n_prompt);
                include_eos = (n_prompt + kept_audio < total_rows);
            }

            std::vector<int32_t> full;
            full.reserve((size_t) (total_rows * width));
            full.insert(full.end(), p_rows.begin(), p_rows.end());
            for (int64_t f = 0; f < kept_audio; ++f) {
                const int32_t c0 = codes_npy.i32[(size_t) f];
                full.push_back(semantic_start + c0);
                for (int64_t b = 0; b < codebooks; ++b) {
                    full.push_back(codes_npy.i32[(size_t) (b * n_audio + f)]);
                }
            }
            if (include_eos) {
                full.push_back(eos_id);
                full.insert(full.end(), (size_t) codebooks, 0);
            }
            it.prompt_rows = n_prompt;
            it.audio_frames = kept_audio;
            it.num_rows = (int64_t) full.size() / width;
            write_npy(it.frames_out, full, {it.num_rows, width}, "<i4");
        }
    }

    // Phase 3: Single-load prefix backbone hidden extraction for all uncached items
    if (any_hidden) {
        const auto loads_fn = [&](const std::string & name) -> bool {
            if (name == "token_embd" || name == "ad.codebook_embd") return true;
            if (name == "output_norm") return split_layer == total_layers;
            if (name.rfind("blk.", 0) == 0) return layer_in_range(name, 0, split_layer);
            return false;
        };

        const int threads = 0;
        std::unique_ptr<ExpertPlacement> placement;
        ggml_backend_t cpu = nullptr;
        if (!ggml_backend_is_cpu(backend) && experts_on_cpu && split_layer > 0) {
            placement = std::make_unique<ExpertPlacement>(
                meta, total_layers, drama3::working_bytes(meta), backend, threads, "Drama 3", loads_fn);
            placement->allow(true);
            cpu = placement->cpu();
        }
        const auto place_fn = [&](const std::string & name) -> ggml_backend_t {
            if (!loads_fn(name)) return nullptr;
            if (placement) return placement->place(name, backend);
            return backend;
        };

        const ModelFile text_model_file(model_path, drama3::model_layout, place_fn);
        const int64_t hidden_dim = text_model_file.size("drama3.text.hidden_size");
        std::unique_ptr<drama3::TextModel> text_model;
        if (split_layer > 0) {
            text_model = std::make_unique<drama3::TextModel>(text_model_file, backend, 0, split_layer, cpu);
        } else {
            text_model = std::make_unique<drama3::TextModel>(text_model_file, backend, 0, 1, cpu);
        }

        size_t done = 0;
        size_t total = 0;
        for (const auto & it : items) {
            if (it.need_hidden) total++;
        }
        for (auto & it : items) {
            if (!it.need_hidden) continue;
            const Npy frames = read_npy(it.frames_out);
            const int64_t n_frames = frames.shape[0];
            text_model->start(n_frames);
            const std::vector<float> emb = text_model->embed(frames.i32, n_frames);
            const std::vector<float> hidden = split_layer > 0 ? text_model->run(emb, n_frames) : emb;
            write_npy(it.hidden_out, hidden, {n_frames, hidden_dim}, "<f4");
            done++;
            std::fprintf(stderr, "[bridge] hidden extract (layer %d) %zu/%zu: %s (%lld rows)\n",
                         split_layer, done, total, it.id.c_str(), (long long) n_frames);
            std::fflush(stderr);
        }
    }

    // Print machine-readable JSON result
    std::printf("{\"ok\":true,\"split_layer\":%d,\"backend\":\"%s\",\"codec_sha256\":\"%s\",\"items\":[",
                split_layer, json_escape(backend_name).c_str(),
                json_escape(meta.str("drama3.codec.sha256")).c_str());
    for (size_t i = 0; i < items.size(); ++i) {
        const auto & it = items[i];
        if (i > 0) std::printf(",");
        std::printf("{\"id\":\"%s\",\"prompt_rows\":%lld,\"num_rows\":%lld,\"audio_frames\":%lld}",
                    json_escape(it.id).c_str(), (long long) it.prompt_rows, (long long) it.num_rows,
                    (long long) it.audio_frames);
    }
    std::printf("]}\n");
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const std::vector<std::string> args = utf8_args(argc, argv);
        if (args.size() < 2) {
            std::fprintf(stderr, "usage: %s <encode-wav|prompt-rows|extract-hidden|prepare-batch> ...\n", args[0].c_str());
            return 2;
        }
        const std::string & cmd = args[1];
        if (cmd == "encode-wav") return cmd_encode_wav(args);
        if (cmd == "prompt-rows") return cmd_prompt_rows(args);
        if (cmd == "extract-hidden") return cmd_extract_hidden(args);
        if (cmd == "prepare-batch") return cmd_prepare_batch(args);
        std::fprintf(stderr, "unknown subcommand: %s\n", cmd.c_str());
        return 2;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "drama3-train-bridge error: %s\n", e.what());
        return 1;
    }
}
