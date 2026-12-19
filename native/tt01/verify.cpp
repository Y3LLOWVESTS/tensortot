// This adapter is compiled only against a matching local llama.cpp checkout.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
using Tokens = std::vector<llama_token>;

static double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}
static void need(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
struct Target {
    llama_model *model;
    llama_context *ctx;
    const llama_vocab *vocab;
    llama_batch batch;
    llama_memory_t memory;
    int size;
    Target(const char *path, int cap, int threads) {
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        model = llama_model_load_from_file(path, mp);
        need(model, "model load failed");
        vocab = llama_model_get_vocab(model);
        size = llama_vocab_n_tokens(vocab);
        auto cp = llama_context_default_params();
        cp.n_ctx = cap;
        cp.n_batch = cap;
        cp.n_ubatch = cap;
        cp.n_threads = cp.n_threads_batch = threads;
        cp.n_seq_max = 1;
        ctx = llama_init_from_model(model,cp);
        need(ctx, "context creation failed");
        memory = llama_get_memory(ctx);
        need(memory, "missing KV memory");
        batch = llama_batch_init(cap,0,1);
    }
    ~Target() {
        llama_batch_free(batch);
        llama_free(ctx);
        llama_model_free(model);
    }
    void score(const llama_token *in, int count, int pos, bool all) {
        batch.n_tokens = count;
        for (int i=0; i<count; ++i) {
            batch.token[i] = in[i];
            batch.pos[i] = pos+i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = all || i+1==count;
        }
        need(llama_decode(ctx,batch)==0,"decode failed");
        llama_synchronize(ctx);
    }
    llama_token greedy(int idx) {
        auto *z = llama_get_logits_ith(ctx,idx);
        need(z,"missing logits");
        int best = 0;
        for (int id=0; id<size; ++id) {
            need(std::isfinite(z[id]),"nonfinite logit");
            if (z[id]>z[best]) best=id;
        }
        return best;
    }
    void prefill(const Tokens &prefix) {
        llama_memory_clear(memory,false);
        score(prefix.data(),int(prefix.size())-1,0,false);
        need(llama_memory_seq_pos_max(memory,0)==int(prefix.size())-2,"prefix depth mismatch");
    }
};
static void experiment(Target &target, const Tokens &prefix, const std::string &name,
                       int reps, const char *dest) {
    int depth = int(prefix.size())-1;
    Tokens trace;
    auto token = prefix.back();
    target.prefill(prefix);
    for (int i=0;i<17;++i) {
        target.score(&token,1,depth+i,true);
        token = target.greedy(0);
        if (llama_vocab_is_eog(target.vocab,token)) break;
        trace.push_back(token);
    }
    std::ofstream ids(std::string(dest)+"/"+name+".native.ids");
    for (auto t:trace) ids << t << "\n";
    need(bool(ids),"writing trace failed");
    std::ofstream raw(std::string(dest)+"/"+name+".verification.tsv");
    raw << "m\trep\tserial_ms\tverify_ms\trollback_only_ms\n";
    for (int m : {4,8,16}) {
        const int n=m+1;
        if (int(trace.size())<n) {
            std::printf("%s\t%d\t%d\tEARLY_EOS\n",name.c_str(),depth,m);
            continue;
        }
        Tokens inputs{prefix.back()};
        inputs.insert(inputs.end(),trace.begin(),trace.begin()+m);
        Tokens got(n);
        double serial=0, verify=0, rollback=0;
        bool exact=true;
        for (int r=0; r<=reps && exact; ++r) {
            double a=0,b=0;
            for (int pass=0;pass<2;++pass) {
                target.prefill(prefix);
                bool batch=(r+pass)%2;
                auto start=Clock::now();
                if (batch) {
                    target.score(inputs.data(),n,depth,true);
                    for (int i=0;i<n;++i) got[i]=target.greedy(i);
                    b=ms(start);
                } else {
                    auto pending=prefix.back();
                    for (int i=0;i<n;++i) {
                        target.score(&pending,1,depth+i,true);
                        pending=got[i]=target.greedy(0);
                    }
                    a=ms(start);
                }
                for (int i=0;i<n;++i) {
                    if (got[i]!=trace[i]) {
                        std::printf("%s\t%d\t%d\tID_DRIFT_%s_at_%d_expected_%d_got_%d\n",
                            name.c_str(),depth,m,batch?"batch":"serial",i,trace[i],got[i]);
                        exact=false;
                        break;
                    }
                }
                if (!exact) break;
            }
            if (!exact) break;
            // Deliberately reject one proposal halfway. Keep the accepted inputs and
            // leave the correction pending. Check its next decision against serial.
            const int j=m/2;
            Tokens bad=inputs;
            bad[j+1]=(bad[j+1]+1)%target.size;
            target.prefill(prefix);
            target.score(bad.data(),n,depth,true);
            for (int i=0;i<=j;++i) need(target.greedy(i)==trace[i],"causal prefix drift");
            const int cut=depth+j+1;
            auto start=Clock::now();
            need(llama_memory_seq_rm(target.memory,0,cut,-1),"KV rollback unsupported");
            llama_synchronize(target.ctx);
            double rm=ms(start);
            need(llama_memory_seq_pos_max(target.memory,0)==cut-1,"wrong KV depth after rejection");
            target.score(&trace[j],1,cut,true);
            need(target.greedy(0)==trace[j+1],"rollback replay drift");
            if (r>0) {
                serial+=a; verify+=b; rollback+=rm;
                raw << m << "\t" << r << "\t" << a << "\t" << b << "\t" << rm << "\n";
            }
        }
        if (!exact) continue;
        need(serial>0 && verify>0 && raw.good(),"invalid timing or output");
        std::printf("%s\t%d\t%d\t%d\t%.4f\t%.4f\t%.4f\t%.3f\t%.4f\n",
            name.c_str(),depth,m,n,serial/(n*reps),verify/reps,rollback/reps,
            serial/verify,(serial/10.-verify)/reps);
    }
}
int main(int argc,char **argv) {
    if (argc!=8) return 2;
    try {
        const int cap=std::stoi(argv[2]), threads=std::stoi(argv[3]), reps=std::stoi(argv[4]);
        need((cap==128||cap==1024)&&threads>=1&&threads<=8&&reps>=1&&reps<=5,"arguments");
        llama_backend_init();
        {
            Target target(argv[1],cap,threads);
            Tokens prefix(cap);
            auto text=std::string(argv[6]);
            int n=llama_tokenize(target.vocab,text.data(),int(text.size()),prefix.data(),cap,true,false);
            need(n>=2&&n+16<=cap,"prefix outside context");
            prefix.resize(n);
            experiment(target,prefix,argv[5],reps,argv[7]);
        }
        llama_backend_free();
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"verification stopped: %s\n",e.what());
        return 1;
    }
}
