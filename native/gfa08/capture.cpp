#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstdint>

constexpr int lanes = 8, width = 6656, block = 256, qbytes = 292;
using Frame = std::array<float, lanes * width>;
struct Observer {
    Frame gate{}, up{};
    int seen[2]{};
    const char *error = nullptr;
};
static void need(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}
static bool observe(ggml_tensor *node, bool ask, void *opaque) {
    auto &o = *static_cast<Observer *>(opaque);
    if (node->op != GGML_OP_MUL_MAT || !node->src[0] || !node->src[1]) return !ask;
    const auto *w = node->src[0];
    int side = std::strcmp(w->name, "blk.0.ffn_gate.weight") == 0 ? 0 :
               std::strcmp(w->name, "blk.0.ffn_up.weight") == 0 ? 1 : -1;
    if (side < 0) return !ask;
    if (ask) return true;
    const auto *x = node->src[1];
    if (o.seen[side]++ || w->type != GGML_TYPE_Q4_K ||
        w->ne[0] != width || w->ne[1] != 19968 ||
        x->type != GGML_TYPE_F32 || x->ne[0] != width || x->ne[1] != lanes ||
        x->ne[2] != 1 || x->ne[3] != 1 || !ggml_is_contiguous(x)) {
        o.error = "unexpected gate/up operand shape, type or duplicate";
        return false;
    }
    auto &dst = side == 0 ? o.gate : o.up;
    ggml_backend_tensor_get(x, dst.data(), 0, sizeof(Frame));
    for (float v : dst) {
        if (!std::isfinite(v)) {
            o.error = "nonfinite activation";
            return false;
        }
    }
    return true;
}
static void write_frame(std::ofstream &raw, std::ofstream &packed, const Frame &f) {
    auto *traits = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    need(traits && traits->from_float && ggml_blck_size(GGML_TYPE_Q8_K) == block &&
         ggml_type_size(GGML_TYPE_Q8_K) == qbytes, "Q8_K layout mismatch");
    raw.write(reinterpret_cast<const char *>(f.data()), sizeof(Frame));
    for (int lane = 0; lane < lanes; ++lane) {
        alignas(64) std::array<unsigned char, width / block * qbytes> q{};
        traits->from_float(f.data() + lane * width, q.data(), width);
        packed.write(reinterpret_cast<const char *>(q.data()), q.size());
    }
    need(raw.good() && packed.good(), "trace write failed");
}
int main(int argc, char **argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: capture MODEL OUT STEPS\n");
        return 2;
    }
    try {
        int steps = std::stoi(argv[3]);
        need(steps >= 2 && steps <= 9, "steps must be 2..9");
        const std::array<const char *, lanes> prompts = {
            "The fisherman cast his line into the quiet river before sunrise.",
            "She opened the book and read the first chapter slowly.",
            "A train traveled through the mountains toward a small town.",
            "The computer calculates a result from the given input.",
            "Fresh bread and soup were served at the kitchen table.",
            "The moon reflects sunlight across the surface of the ocean.",
            "We need to organize the workshop before starting the repair.",
            "Write a simple explanation of why leaves change color in autumn."
        };
        ggml_backend_load_all();
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.load_mode = LLAMA_LOAD_MODE_MMAP;
        mp.use_extra_bufts = false;
        auto *model = llama_model_load_from_file(argv[1], mp);
        need(model, "llama.cpp cannot load checkpoint; use an engine supporting muse-glimmer");
        const auto *vocab = llama_model_get_vocab(model);
        std::array<std::vector<llama_token>, lanes> seq;
        for (int l = 0; l < lanes; ++l) {
            seq[l].resize(128);
            auto n = llama_tokenize(vocab, prompts[l], std::strlen(prompts[l]),
                                    seq[l].data(), int(seq[l].size()), true, false);
            need(n >= steps, "fixture tokenizes to too few tokens");
            seq[l].resize(n);
        }
        Observer obs;
        auto cp = llama_context_default_params();
        cp.n_ctx = 256;
        cp.n_batch = lanes;
        cp.n_ubatch = lanes;
        cp.n_seq_max = lanes;
        cp.n_threads = cp.n_threads_batch = 4;
        cp.offload_kqv = false;
        cp.cb_eval = observe;
        cp.cb_eval_user_data = &obs;
        auto *ctx = llama_init_from_model(model, cp);
        need(ctx, "context creation failed");
        auto memory = llama_get_memory(ctx);
        need(memory, "missing sequence memory");
        auto b = llama_batch_init(lanes, 0, 1);
        std::string dir(argv[2]);
        std::ofstream raw(dir + "/activations.f32", std::ios::binary);
        std::ofstream packed(dir + "/activations.q8k", std::ios::binary);
        std::ofstream ids(dir + "/tokens.tsv");
        need(raw.good() && packed.good() && ids.good(), "cannot open trace files");
        ids << "step\tlane\ttoken_id\n";
        for (int t = 0; t < steps; ++t) {
            obs.seen[0] = obs.seen[1] = 0;
            obs.error = nullptr;
            b.n_tokens = lanes;
            for (int l = 0; l < lanes; ++l) {
                b.token[l] = seq[l][t];
                b.pos[l] = t;
                b.n_seq_id[l] = 1;
                b.seq_id[l][0] = l;
                b.logits[l] = true;
                ids << t << '\t' << l << '\t' << seq[l][t] << '\n';
            }
            std::printf("Capture step %d/%d\n", t + 1, steps);
            std::fflush(stdout);
            auto status = llama_decode(ctx, b);
            llama_synchronize(ctx);
            need(!obs.error, obs.error ? obs.error : "observer");
            need(status == 0, "decode failed");
            need(obs.seen[0] == 1 && obs.seen[1] == 1, "both FFN projection operands not observed");
            need(std::memcmp(obs.gate.data(), obs.up.data(), sizeof(Frame)) == 0,
                 "gate and up activation mismatch");
            for (int l = 0; l < lanes; ++l)
                need(llama_memory_seq_pos_max(memory, l) == t, "sequence position mismatch");
            write_frame(raw, packed, obs.gate);
        }
        raw.close(); packed.close(); ids.close();
        need(raw.good() && packed.good() && ids.good(), "trace close failed");
        llama_batch_free(b);
        llama_free(ctx); llama_model_free(model); llama_backend_free();
        std::printf("CAPTURE PASS | %d steps | eight independent teacher-forced sequences | gate/up bit-equal\n", steps);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "GFA08 capture: %s\n", e.what());
        return 1;
    }
}
