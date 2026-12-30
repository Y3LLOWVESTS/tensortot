#pragma once
#include "../gfa13/common.hpp"
#include "../gfa13/stream.h"
#include "../gfa_next/options.h"

static std::string prompt_text(const std::string &name){
    if(name=="repeat"){
        std::string result;
        for(int i=0;i<5;i++)result+=" red blue green yellow";
        return result;
    }
    if(name=="story")return "At the end of a long day, the fisherman pulled his boat up on the beach and found";
    if(name=="code")return "fn square(x: i32) -> i32 { x * x }\nfn cube(x: i32) -> i32 {";
    if(name=="chat")return "User: Why does the sky look blue? Please explain in one sentence.\nAssistant:";
    throw std::runtime_error("unknown fixture");
}

// Use identical context and batch capacity across the arms of one comparison.
struct Qwen {
    llama_model *model;
    llama_context *ctx;
    const llama_vocab *v;
    Tokens prompt;
    llama_batch b;
    int capacity;
    static constexpr int nv=202048;
    Qwen(const char *path,const std::string &fixture,int limit,int cap):capacity(cap){
        guard();
        struct stat st{};
        check(!stat(path,&st)&&st.st_size==15686273440LL,"expected Glimmer 1.5 Q4_K");
        llama_log_set([](ggml_log_level level,const char *s,void*){
            if(level>=GGML_LOG_LEVEL_ERROR)fputs(s,stderr);
        },nullptr);
        ggml_backend_load_all();llama_backend_init();
        auto m=llama_model_default_params();
        m.n_gpu_layers=0;m.use_extra_bufts=false;m.load_mode=LLAMA_LOAD_MODE_MMAP;
        m.progress_callback=[](float,void*){return true;};
        model=llama_model_load_from_file(path,m);check(model,"model load");
        v=llama_model_get_vocab(model);check(llama_vocab_n_tokens(v)==nv,"vocabulary");
        const auto text=prompt_text(fixture);
        prompt.resize(64);
        int n=llama_tokenize(v,text.data(),int(text.size()),prompt.data(),64,true,false);
        check(n>1&&n<=64,"prompt length");prompt.resize(n);
        auto c=llama_context_default_params();
        c.n_ctx=(n+limit<=256?256:n+limit<=512?512:1024);c.n_batch=c.n_ubatch=capacity;c.n_seq_max=1;
        c.n_threads=c.n_threads_batch=4;c.offload_kqv=false;
        ctx=llama_init_from_model(model,c);check(ctx,"context");
        check(llama_n_ctx(ctx)>=n+limit&&llama_n_batch(ctx)>=cap&&llama_n_ubatch(ctx)>=cap,"runtime batch limits");
        b=llama_batch_init(capacity,0,1);
        printf("fixture=%s prompt_tokens=%d ctx=%u batch=%u ubatch=%u\n",fixture.c_str(),n,
               llama_n_ctx(ctx),llama_n_batch(ctx),llama_n_ubatch(ctx));
    }
    void feed(const Tokens &in,int pos,bool all){
        check(!in.empty()&&int(in.size())<=capacity,"invalid batch");
        b.n_tokens=int(in.size());
        for(int i=0;i<b.n_tokens;i++){
            b.token[i]=in[i];b.pos[i]=pos+i;b.n_seq_id[i]=1;b.seq_id[i][0]=0;
            b.logits[i]=all||i==b.n_tokens-1;
        }
        check(!llama_decode(ctx,b),"decode");llama_synchronize(ctx);
    }
    const float *scores(int i){
        auto p=llama_get_logits_ith(ctx,i);check(p,"scores");return p;
    }
    llama_token pick(int i){
        auto p=scores(i);const auto top=std::max_element(p,p+nv);
        check(std::isfinite(*top),"nonfinite winner");return llama_token(top-p);
    }
    ~Qwen(){llama_batch_free(b);llama_free(ctx);llama_model_free(model);llama_backend_free();}
};

#ifndef NEXT_STOCK
struct Binding {
    int fd;
    int q4=0, q6=0;
    uint64_t bytes=0;
    explicit Binding(const char *path,int nv) {
        const bool disk=nv==202048;
        fd=open(path,O_RDONLY);
        struct stat st{};
        check(fd>=0 && fstat(fd,&st)==0,"open GGUF");
        if(disk)check(fcntl(fd,F_NOCACHE,1)==0,"uncached reads");
        auto *g=gguf_init_from_file(path,{true,nullptr});
        check(g,"directory");
        t13_init(fd,!disk);
        for(int64_t i=0;i<gguf_get_n_tensors(g);++i) {
            const auto type=gguf_get_tensor_type(g,i);
            if(type!=GGML_TYPE_Q4_K && !(disk && type==GGML_TYPE_Q6_K))continue;
            const char *name=gguf_get_tensor_name(g,i);
            if(!strcmp(name,"token_embd.weight"))continue;
            const auto *ne=gguf_get_tensor_ne(g,i);
            const auto len=gguf_get_tensor_size(g,i);
            const auto off=gguf_get_data_offset(g)+gguf_get_tensor_offset(g,i);
            const size_t block=type==GGML_TYPE_Q4_K?144:210;
            check(ne[0]>0 && ne[0]<=32768 && ne[0]%256==0 &&
                  ne[1]>0 && ne[1]<=202048 && ne[2]==1 && ne[3]==1 &&
                  len==ne[0]/256*block*ne[1] && off<=uint64_t(st.st_size) &&
                  len<=uint64_t(st.st_size)-off,"tensor range");
            t13_add(name,off,int(ne[0]),int(ne[1]),int(type));
            bytes+=len;
            if(type==GGML_TYPE_Q4_K)++q4;else ++q6;
        }
        gguf_free(g);
        check(disk && q4==417 && q6==0 && bytes==14911064064ULL,"quantization inventory");
        printf("mode=%s q4=%d q6=%d logical_B=%llu\n",disk?"stream":"resident",q4,q6,(unsigned long long)bytes);
        fflush(stdout);
    }
    void coverage(uint64_t previous,uint64_t offset)const{
        check(t13_calls()-previous==uint64_t(q4+q6) && t13_bytes()-offset==bytes,"projection coverage");
    }
    ~Binding(){close(fd);}
};
#else
struct Binding {
    static constexpr int q4=0,q6=0;
    Binding(const char *,int){}
    void coverage(uint64_t,uint64_t)const{}
};
#endif
