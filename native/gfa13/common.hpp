#pragma once
#include "llama.h"
#include "ggml-backend.h"
#include "gguf.h"
#include <libproc.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/mount.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
using Tokens=std::vector<llama_token>;
using Clock=std::chrono::steady_clock;
static void check(bool ok,const char *s){if(!ok)throw std::runtime_error(s);}
static int64_t us(){return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now().time_since_epoch()).count();}
static int64_t reads(){
    rusage_info_v2 r{};
    return proc_pid_rusage(getpid(),RUSAGE_INFO_V2,(rusage_info_t*)&r)?-1:int64_t(r.ri_diskio_bytesread);
}
static void guard(const char *phase="setup"){
    FILE *v=popen("/usr/bin/vm_stat","r");
    check(v,"vm_stat");
    long long n=-1;char line[256];
    while(fgets(line,sizeof line,v))if(sscanf(line,"Swapouts: %lld",&n)==1)break;
    pclose(v);check(n>=0,"swap counter");
    struct statfs fs{};check(!statfs(".",&fs),"disk status");
    const uint64_t free_bytes=uint64_t(fs.f_bavail)*fs.f_bsize;
    check(free_bytes>3ULL*1024*1024*1024,"low disk space");
    static long long start=n;
    const long long max_pages=free_bytes<4ULL*1024*1024*1024?65536:131072;
    if(n<start || n-start>=max_pages)fprintf(stderr,"phase=%s swapout_delta_pages=%lld limit_pages=%lld\n",phase,n-start,max_pages);
    check(n>=start && n-start<max_pages,"system swap-out limit between calls");start=n;
    FILE *m=popen("/usr/bin/memory_pressure -Q","r");check(m,"memory pressure");int avail=-1;
    while(fgets(line,sizeof line,m))if(sscanf(line,"System-wide memory free percentage: %d",&avail)==1)break;
    pclose(m);check(avail>=15,"low memory headroom");
}
struct Engine {
    llama_model *model; llama_context *ctx; const llama_vocab *v; int nv;
    Tokens prompt; llama_batch b;
    Engine(const char *path,const std::string &fixture){
        struct stat st{};check(!stat(path,&st)&&(st.st_size==19077344LL||st.st_size==105454432LL||st.st_size==19762149024LL),"checkpoint size");
        guard();
        llama_log_set([](ggml_log_level level,const char *s,void*){if(level>=GGML_LOG_LEVEL_ERROR)fputs(s,stderr);},nullptr);
        ggml_backend_load_all();llama_backend_init();
        auto m=llama_model_default_params();m.n_gpu_layers=0;m.use_extra_bufts=false;m.load_mode=LLAMA_LOAD_MODE_MMAP;
        m.progress_callback=[](float,void*){return true;};
        model=llama_model_load_from_file(path,m);check(model,"model load");
        v=llama_model_get_vocab(model);nv=llama_vocab_n_tokens(v);check(nv==(st.st_size==19077344LL?32000:st.st_size==105454432LL?49152:151936),"vocabulary");
        auto c=llama_context_default_params();c.n_ctx=256;c.n_batch=64;c.n_ubatch=64;c.n_seq_max=1;
        c.n_threads=c.n_threads_batch=4;c.offload_kqv=false;
        ctx=llama_init_from_model(model,c);check(ctx,"context");
        b=llama_batch_init(64,0,1);
        std::string text;
        if(fixture=="repeat")for(int i=0;i<5;++i)text+=" red blue green yellow";
        else if(fixture=="story")text="At the end of a long day, the fisherman pulled his boat up on the beach and found";
        else throw std::runtime_error("fixture");
        prompt.resize(64);
        int n=llama_tokenize(v,text.data(),int(text.size()),prompt.data(),64,true,false);
        check(n>1&&n<=64,"tokenization");prompt.resize(n);
        printf("GFA13 | %s | %d prompt tokens | one sequence | greedy CPU | 4 workers\n",fixture.c_str(),n);fflush(stdout);
    }
    void feed(const Tokens &in,int pos,bool all){
        check(!in.empty()&&in.size()<=64,"batch");
        b.n_tokens=int(in.size());
        for(int i=0;i<b.n_tokens;++i){b.token[i]=in[i];b.pos[i]=pos+i;b.n_seq_id[i]=1;b.seq_id[i][0]=0;b.logits[i]=all||i==b.n_tokens-1;}
        check(!llama_decode(ctx,b),"decode");llama_synchronize(ctx);
    }
    const float *scores(int i){auto p=llama_get_logits_ith(ctx,i);check(p,"scores");return p;}
    llama_token pick(int i){auto p=scores(i);const auto top=std::max_element(p,p+nv);check(std::isfinite(*top),"nonfinite");return llama_token(top-p);}
    int64_t prefill(){
        guard();auto t=us();feed(Tokens(prompt.begin(),prompt.end()-1),0,false);
        int64_t elapsed=us()-t;printf("prefill_us=%lld\n",(long long)elapsed);fflush(stdout);return elapsed;
    }
    ~Engine(){llama_batch_free(b);llama_free(ctx);llama_model_free(model);llama_backend_free();}
};
