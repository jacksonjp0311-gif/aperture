// Aperture — Open. llama.cpp b12977, one prefill per prompt, no generation.
#include "llama.h"
#include "ggml-backend.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;
using namespace std;

static void check(bool ok, const string &what) {
    if (!ok) throw runtime_error(what);
}

static int number(const string &s) {
    int i = -1;
    const char *end = s.data() + s.size();
    auto r = from_chars(s.data(), end, i);
    return r.ec == errc{} && r.ptr == end && i >= 0 ? i : -1;
}

static set<int> select_layers(string arg, int n) {
    set<int> result;
    if (arg == "all") {
        for (int i = 0; i < n; ++i) result.insert(i);
        return result;
    }
    for (;;) {
        auto comma = arg.find(',');
        auto key = arg.substr(0, comma);
        int i = key == "early" ? 0 : key == "middle" ? n/2 : key == "late" ? n-1 : number(key);
        check(i >= 0 && i < n, "invalid layer '" + key + "' for " + to_string(n) + " layers");
        result.insert(i);
        if (comma == string::npos) return result;
        arg.erase(0, comma + 1);
    }
}

struct Capture {
    int width = 0, tokens = 0, count = 0;
    int64_t channels = 0;
    set<int> selected;
    vector<vector<float>> values;
    vector<string> native;
    vector<string> observed;
    string error;

    string missing(int i) const {
        const string suffix = "-" + to_string(i);
        string msg = "missing l_last" + suffix + " / l_out" + suffix + "; observed tensor names:";
        if (observed.empty()) return msg + " none (cb_eval was never queried)";
        for (const string &s : observed) {
            if (s.rfind("l_", 0) == 0 || s.find("resid") != string::npos ||
                (s.size() >= suffix.size() && s.compare(s.size()-suffix.size(), suffix.size(), suffix) == 0))
                msg += " " + s;
        }
        msg += "; final nodes:";
        for (size_t j = observed.size() > 8 ? observed.size()-8 : 0; j < observed.size(); ++j)
            msg += " " + observed[j];
        return msg;
    }
};

// A standard stream has ggml dimensions [width, tokens, 1, 1].
// A wide stream has [width, channels, tokens, 1]. The last block may
// already have been cropped to one position. Do not confuse the channel
// dimension with the token count when these two numbers happen to match.
static void copy_final(Capture &c, ggml_tensor *t, int i) {
    const string label = c.native[i] + " (" + t->name + ")";
    auto *ne = t->ne;
    string shape = "[" + to_string(ne[0]) + "," + to_string(ne[1]) + "," +
                   to_string(ne[2]) + "," + to_string(ne[3]) + "]";
    check(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t),
          label + ": expected contiguous float32, got " + ggml_type_name(t->type) + " " + shape);
    bool last = i == c.count - 1;
    bool flat = ne[2] == 1 && (ne[1] == c.tokens || (last && ne[1] == 1));
    bool wide = ne[2] == c.tokens || (last && ne[2] == 1);
    if (c.channels) {
        flat = flat && c.channels == 1;
        wide = wide && ne[1] == c.channels;
    }
    check(ne[0] == c.width && ne[1] > 0 && ne[3] == 1 && (flat || wide),
          label + ": unsupported residual shape " + shape + " for " + to_string(c.tokens) + " tokens");
    check(!(flat && wide && ne[1] != 1), label + ": ambiguous token/channel axes " + shape);
    c.channels = flat ? 1 : ne[1];
    auto &v = c.values[i];
    v.resize(c.width * c.channels);
    int axis = flat ? 1 : 2;
    ggml_backend_tensor_get(t, v.data(), (ne[axis]-1)*t->nb[axis], v.size()*sizeof(float));
}

static bool cb_eval(ggml_tensor *t, bool ask, void *opaque) noexcept {
    auto &c = *static_cast<Capture *>(opaque);
    try {
        if (!c.tokens || !c.error.empty()) return false;
        if (ask) c.observed.emplace_back(t->name);
        const bool alias = strncmp(t->name, "l_last-", 7) == 0;
        if (!alias && strncmp(t->name, "l_out-", 6) != 0) return false;
        int i = number(t->name + (alias ? 7 : 6));
        if (i < 0 || i >= c.count) return false;
        if (ask) {
            // Use an uncropped node's shape even for a last-only selection.
            // No values from unselected layers are requested or copied.
            if (!c.channels && i != c.count-1 && t->ne[0] == c.width && t->ne[3] == 1) {
                if (t->ne[2] == c.tokens) c.channels = t->ne[1];
                else if (t->ne[2] == 1 && t->ne[1] == c.tokens) c.channels = 1;
            }
            if (!c.selected.count(i)) return false;
            check(c.native[i].empty(), "duplicate residual: " + c.native[i] + " and " + t->name);
            c.native[i] = t->name;
            // Qwen4Exp names its post-FFN tensor l_last-i. Change only the
            // debug label after graph placement, preserving every value.
            if (alias) ggml_format_name(t, "l_out-%d", i);
            return true;
        }
        check(!alias && !c.native[i].empty() && c.values[i].empty(),
              string("unexpected callback for ") + t->name);
        copy_final(c, t, i);
        // Restore the name for cached graph reuse and provenance.
        ggml_set_name(t, c.native[i].c_str());
        return true;
    } catch (const exception &e) {
        c.error = e.what();
        return false;
    }
}

static void save_npy(const fs::path &path, const vector<float> &v) {
    // NumPy v1.0 on little-endian hosts. The vector is already float32.
    string h = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + to_string(v.size()) + ",), }";
    h.append((64 - (10 + h.size() + 1) % 64) % 64, ' ');
    h += '\n';
    uint16_t len = static_cast<uint16_t>(h.size());
    ofstream f;
    f.exceptions(ios::failbit | ios::badbit);
    f.open(path, ios::binary);
    f.write("\x93NUMPY\x01\x00", 8);
    f.write(reinterpret_cast<const char *>(&len), 2);
    f.write(h.data(), len);
    f.write(reinterpret_cast<const char *>(v.data()), v.size()*sizeof(float));
    f.close();
}

struct Prompt {
    string id;
    vector<llama_token> tokens;
};

int main(int argc, char **argv) try {
    check(argc == 7, "capture RUNTIME_DIR MODEL.gguf prompts.json NEW_OUTPUT_DIR LAYERS CTX");
    uint16_t endian = 1;
    check(*reinterpret_cast<unsigned char *>(&endian) == 1 && sizeof(float) == 4,
          "a little-endian float32 host is required");
    int capacity = number(argv[6]);
    check(capacity >= 512, "context must be at least 512");
    const auto inputs = json::parse(ifstream(fs::u8path(argv[3])));
    check(inputs.is_array() && !inputs.empty(), "expected a nonempty prompt array");
    const auto root = fs::u8path(argv[4]);
    check(!fs::exists(root), "use a new capture directory");
    ggml_backend_load_all_from_path(argv[1]);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    auto *model = llama_model_load_from_file(argv[2], mp);
    check(model, "llama_model_load_from_file failed");
    char arch[128] = {};
    check(llama_model_meta_val_str(model, "general.architecture", arch, sizeof arch) > 0,
          "missing GGUF general.architecture");
    const auto *vocab = llama_model_get_vocab(model);
    Capture c;
    c.width = llama_model_n_embd(model);
    c.count = llama_model_n_layer(model);
    check(c.count > 0 && c.width > 0 && vocab, "missing layers, embedding width or vocabulary");
    const bool encoder = llama_model_has_encoder(model);
    check(!(encoder && llama_model_has_decoder(model)),
          string(arch) + ": ambiguous encoder/decoder l_last-i or l_out-i tensors");
    char hc[32] = {};
    if (llama_model_meta_val_str(model, (string(arch) + ".hyper_connection.count").c_str(), hc, sizeof hc) > 0) {
        c.channels = number(hc);
        check(c.channels > 0, "invalid hyper_connection.count");
    }
    c.selected = select_layers(argv[5], c.count);

    vector<Prompt> prompts;
    set<string> ids;
    int batch_size = 128;
    for (const auto &p : inputs) {
        const string id = p.at("prompt_id"), text = p.at("prompt");
        check(!id.empty() && id.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-") == string::npos
              && ids.insert(id).second, "invalid or duplicate prompt ID: " + id);
        check(!text.empty() && text.size() < numeric_limits<int>::max(), id + ": invalid prompt length");
        int required = llama_tokenize(vocab, text.data(), int(text.size()), nullptr, 0, true, false);
        check(required < 0 && required >= -capacity, id + ": invalid token count or prompt exceeds context (" +
              to_string(-int64_t(required)) + " tokens, capacity " + to_string(capacity) + ")");
        int nt = -required;
        vector<llama_token> tok(nt);
        check(llama_tokenize(vocab, text.data(), int(text.size()), tok.data(), nt, true, false) == nt,
              id + ": tokenization failed");
        batch_size = max(batch_size, nt);
        prompts.push_back({id, std::move(tok)});
    }

    auto cp = llama_context_default_params();
    cp.n_ctx = capacity;
    cp.n_batch = cp.n_ubatch = batch_size;
    if (string(arch) == "qwen4exp") cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval = cb_eval;
    cp.cb_eval_user_data = &c;
    auto *ctx = llama_init_from_model(model, cp);
    check(ctx, "llama_init_from_model with cb_eval failed");
    check(llama_n_ubatch(ctx) >= uint32_t(batch_size), "runtime cannot accommodate a single prompt batch");
    auto *batch = llama_batch_ext_init(ctx);
    check(batch, "llama_batch_ext_init failed");
    check(fs::create_directories(root), "output directory already exists");
    json manifest = {{"status", "Open"}, {"model", fs::u8path(argv[2]).filename().u8string()},
        {"architecture", arch}, {"layers", c.count}, {"selected_layers", c.selected},
        {"embedding", c.width}, {"position", "last prompt token"}, {"alias", "l_out"},
        {"context", capacity}, {"batch", batch_size}, {"prompts", json::array()}};
    for (const auto &p : prompts) {
        const auto &id = p.id;
        int nt = int(p.tokens.size());
        if (auto *mem = llama_get_memory(ctx)) llama_memory_clear(mem, true);
        llama_batch_ext_clear(batch);
        for (int j = 0; j < nt; ++j) {
            llama_pos pos = j;
            check(llama_batch_ext_add_token(batch, 0, p.tokens[j]) == j &&
                  llama_batch_ext_set_pos(batch, j, &pos), id + ": invalid batch position");
        }
        check(llama_batch_ext_set_output_logits(batch, nt-1, true), id + ": cannot set last output");
        c.values.assign(c.count, {});
        c.native.assign(c.count, {});
        c.observed.clear();
        c.tokens = nt;
        int rc = llama_process(ctx, encoder ? LLAMA_PROCESS_TYPE_ENCODE : LLAMA_PROCESS_TYPE_DECODE, batch);
        llama_synchronize(ctx);
        c.tokens = 0;
        check(c.error.empty(), id + ": " + c.error);
        check(rc == 0, id + ": llama_process returned " + to_string(rc));
        json names = json::object();
        for (int i : c.selected) {
            if (c.values[i].empty()) throw runtime_error(id + ": " + c.missing(i));
            names[to_string(i)] = c.native[i];
            for (float x : c.values[i]) check(isfinite(x), id + ": nonfinite " + c.native[i]);
        }
        if (!manifest.contains("native_names")) manifest["native_names"] = names;
        check(manifest["native_names"] == names, id + ": changed residual names " + names.dump());
        check(fs::create_directory(root / id), id + ": existing prompt directory");
        for (int i : c.selected)
            save_npy(root / id / ("l_out-" + to_string(i) + ".npy"), c.values[i]);
        manifest["prompts"].push_back({{"prompt_id", id}, {"tokens", p.tokens}});
        cout << "Open " << id << " tokens=" << nt << " layers=" << c.selected.size()
             << " shape=" << c.width << "x" << c.channels << endl;
    }
    manifest["channels"] = c.channels;
    ofstream out(root / "manifest.json");
    out.exceptions(ios::failbit | ios::badbit);
    out << manifest.dump(2) << '\n';
    out.close();
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const exception &e) {
    cerr << "Aperture [Open]: " << e.what() << endl;
    return 1;
}
