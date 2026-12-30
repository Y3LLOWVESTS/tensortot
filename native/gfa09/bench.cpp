#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {
void gfa09_set_mode(int);
uint64_t gfa09_hits();
uint64_t gfa09_checks();
}
using Clock = std::chrono::steady_clock;
constexpr int lanes = 8;
static void need(bool x, const char *why) { if (!x) throw std::runtime_error(why); }
struct Result {
    std::vector<llama_token> ids;
    std::vector<float> logits;
    double sec = 0;
    uint64_t hits = 0, checks = 0;
};
static Result run(llama_context *ctx, const llama_vocab *vocab,
                  const std::array<llama_token, lanes>& starts,
                  int steps, int mode) {
    gfa09_set_mode(mode);
    const char *label = mode == 1 ? "Shared8" : mode == 2 ? "Packed8" : "Stock8";
    auto mem = llama_get_memory(ctx);
    need(mem != nullptr, "no KV memory");
    llama_memory_clear(mem, true);
    auto b = llama_batch_init(lanes, 0, 1);
    auto curr = starts;
    Result result;
    const int n = llama_vocab_n_tokens(vocab);
    result.ids.reserve(steps * lanes);
    result.logits.reserve(size_t(steps) * lanes * n);
    for (int t = 0; t < steps; ++t) {
        b.n_tokens = lanes;
        for (int l = 0; l < lanes; ++l) {
            b.token[l] = curr[l];
            b.pos[l] = t;
            b.n_seq_id[l] = 1;
            b.seq_id[l][0] = l;
            b.logits[l] = true;
        }
        auto start = Clock::now();
        need(llama_decode(ctx, b) == 0, "decode failed");
        llama_synchronize(ctx);
        for (int l = 0; l < lanes; ++l) {
            const float *p = llama_get_logits_ith(ctx, l);
            need(p != nullptr, "missing logits");
            auto id = llama_token(std::max_element(p, p+n)-p);
            need(!llama_vocab_is_eog(vocab, id), "early EOG; no fixed-length comparison");
            curr[l] = id;
            result.ids.push_back(id);
        }
        result.sec += std::chrono::duration<double>(Clock::now()-start).count();
        for (int l = 0; l < lanes; ++l) {
            const float *p = llama_get_logits_ith(ctx, l);
            result.logits.insert(result.logits.end(), p, p+n);
            need(llama_memory_seq_pos_max(mem, l) == t, "KV sequence position mismatch");
        }
        std::printf("%s | round %d/%d | %.2f cumulative s\n", label, t+1, steps, result.sec);
        std::fflush(stdout);
    }
    result.hits = gfa09_hits();
    result.checks = gfa09_checks();
    llama_batch_free(b);
    return result;
}
int main(int argc, char **argv) {
    if (argc != 5) { std::fprintf(stderr, "usage: gfa09 MODEL STEPS stock-first|shared-first stock|packed|both\n"); return 2; }
    try {
        const int steps = std::stoi(argv[2]);
        need(steps >= 2 && steps <= 4, "steps must be 2..4");
        const std::string order(argv[3]), baseline(argv[4]);
        need(baseline == "stock" || baseline == "packed" || baseline == "both", "invalid baseline");
        need(order == "stock-first" || order == "shared-first", "invalid order");
        ggml_backend_load_all();
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.load_mode = LLAMA_LOAD_MODE_MMAP;
        mp.use_extra_bufts = false;
        auto *model = llama_model_load_from_file(argv[1], mp);
        need(model, "model load failed");
        const auto *vocab = llama_model_get_vocab(model);
        const std::array<const char *, lanes> text = {"The", "She", "A", "We", "Fresh", "Moon", "Write", "Hello"};
        std::array<llama_token, lanes> starts{};
        for (int l = 0; l < lanes; ++l) {
            llama_token buf[16];
            const int n = llama_tokenize(vocab, text[l], std::strlen(text[l]), buf, 16, false, false);
            need(n > 0 && n <= 16, "fixture tokenize failed");
            starts[l] = buf[0];
        }
        auto cp = llama_context_default_params();
        cp.n_ctx = 256;
        cp.n_batch = lanes;
        cp.n_ubatch = lanes;
        cp.n_seq_max = lanes;
        cp.n_threads = cp.n_threads_batch = 4;
        cp.offload_kqv = false;
        auto *ctx = llama_init_from_model(model, cp);
        need(ctx, "context creation failed");
        Result stock, packed, shared;
        const bool do_stock = baseline != "packed", do_packed = baseline != "stock";
        std::printf("GFA09 | %d steps | eight independent greedy streams | %s | %s\n", steps, order.c_str(), baseline.c_str());
        std::fflush(stdout);
        if (order == "shared-first") shared = run(ctx, vocab, starts, steps, 1);
        if (do_stock) stock = run(ctx, vocab, starts, steps, 0);
        if (do_packed) packed = run(ctx, vocab, starts, steps, 2);
        if (order == "stock-first") shared = run(ctx, vocab, starts, steps, 1);
        need(shared.hits > 0 && shared.checks > 0 && (!do_stock || stock.hits == 0) && (!do_packed || packed.hits == shared.hits), "native dispatch evidence failed");
        std::printf("Native dispatch | %llu Shared8 calls | %llu exact dot checks\n",(unsigned long long)shared.hits,(unsigned long long)shared.checks);
        auto compare = [&](const Result &stock, const char *baseline_name, bool strict) {
        size_t eq = 0, ids = 0;
        const size_t per_round = size_t(lanes) * llama_vocab_n_tokens(vocab);
        size_t first_round_eq = 0; double first_round_max = 0;
        double max_abs = 0;
        need(stock.logits.size() == shared.logits.size(), "logit size mismatch");
        for (size_t i = 0; i < stock.logits.size(); ++i) {
            float a = stock.logits[i], b = shared.logits[i];
            need(std::isfinite(a) && std::isfinite(b), "nonfinite logit");
            eq += std::memcmp(&a, &b, sizeof(float)) == 0;
            max_abs = std::max(max_abs, std::abs(double(a)-double(b)));
            if (i < per_round) {
                first_round_eq += std::memcmp(&a, &b, sizeof(float)) == 0;
                first_round_max = std::max(first_round_max, std::abs(double(a)-double(b)));
            }
        }
        for (size_t i = 0; i < stock.ids.size(); ++i) ids += stock.ids[i] == shared.ids[i];
        const double count = steps*lanes;
        std::printf("%s  | %.4f aggregate tok/s | %.4f tok/s/stream | %.2f s\n", baseline_name, count/stock.sec, steps/stock.sec, stock.sec);
        std::printf("Shared8 | %.4f aggregate tok/s | %.4f tok/s/stream | %.2f s | %.3fx %s\n", count/shared.sec, steps/shared.sec, shared.sec, stock.sec/shared.sec, baseline_name);
        std::printf("Correctness | greedy IDs %zu/%zu | logit bits %zu/%zu | max abs %.9g | native calls %llu | exact dot checks %llu\n",
                    ids, stock.ids.size(), eq, stock.logits.size(), max_abs,
                    (unsigned long long)shared.hits, (unsigned long long)shared.checks);
        std::printf("First round | logit bits %zu/%zu | max abs %.9g\n", first_round_eq, per_round, first_round_max);
        const bool ok = ids == stock.ids.size() && (!strict || eq == stock.logits.size());
        std::printf("%s | %s comparison | %s native logits\n", ok ? "PASS" : "FAIL", baseline_name, eq == stock.logits.size() ? "bitwise-identical" : "not bitwise-identical");
        return ok;
        };
        const bool stock_ok = !do_stock || compare(stock, "Stock8", false);
        const bool packed_ok = !do_packed || compare(packed, "Packed8", true);
        llama_free(ctx); llama_model_free(model); llama_backend_free();
        std::printf("GFA09 | %s | stock greedy %s | exact packed %s | eight-stream throughput only\n",
                    (packed_ok && (do_packed || stock_ok)) ? "COMPLETE" : "FAIL",
                    do_stock ? (stock_ok ? "PASS" : "FAIL") : "SKIP", do_packed ? (packed_ok ? "PASS" : "FAIL") : "SKIP");
        return packed_ok && (do_packed || stock_ok) ? 0 : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "GFA09: %s\n", e.what());
        return 1;
    }
}
