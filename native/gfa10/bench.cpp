#include "layout.h"
#include "llama.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/resource.h>
#include <sys/stat.h>

extern "C" int gfa10_integer_audit(void);
extern "C" void quantize_row_q8_K(const float *,void *,int64_t);
using Clock=std::chrono::steady_clock;
static void need(bool x,const char *why){if(!x)throw std::runtime_error(why);}
static double ms(Clock::time_point from){return std::chrono::duration<double,std::milli>(Clock::now()-from).count();}
static void exact(const std::vector<float>& a,const std::vector<float>& b,const char *label) {
    need(a.size()==b.size(),"score shape mismatch");
    for(size_t i=0;i<a.size();++i) {
        if(!std::isfinite(a[i])||!std::isfinite(b[i])||memcmp(&a[i],&b[i],4)) {
            fprintf(stderr,"%s | first differing score %zu | %.9g %.9g\n",label,i,a[i],b[i]);
            throw std::runtime_error("score comparison failed");
        }
    }
}
struct Range{uint64_t off,bytes;int64_t width,rows;};
static Range projection_range(const char *path) {
    struct stat st{};
    need(!stat(path,&st)&&st.st_size==15686273440LL,"Glimmer file size mismatch");
    auto *g=gguf_init_from_file(path,{true,nullptr});
    need(g!=nullptr,"GGUF metadata");
    const int64_t id=gguf_find_tensor(g,"blk.0.ffn_up.weight");
    need(id>=0&&gguf_get_tensor_type(g,id)==GGML_TYPE_Q4_K,"projection type");
    const auto *ne=gguf_get_tensor_ne(g,id);
    need(ne[0]==6656&&ne[1]==19968&&ne[2]==1&&ne[3]==1,"projection shape");
    const uint64_t off=gguf_get_data_offset(g)+gguf_get_tensor_offset(g,id),size=gguf_get_tensor_size(g,id);
    need(size==74760192&&off<=uint64_t(st.st_size)-size,"projection range");
    Range r{off,size,ne[0],ne[1]};
    gguf_free(g);
    return r;
}
struct Graph {
    ggml_context *ctx=nullptr;
    ggml_tensor *w=nullptr,*x=nullptr,*y=nullptr;
    ggml_cgraph *g=nullptr;
    ggml_threadpool *pool=nullptr;
    ggml_cplan plan{};
    std::vector<uint8_t> work;
    Graph(int k,int rows,int threads) {
        const size_t bytes=ggml_row_size(GGML_TYPE_Q4_K,k)*rows;
        ctx=ggml_init({bytes+8*1024*1024,nullptr,false});need(ctx!=nullptr,"graph alloc");
        w=ggml_new_tensor_2d(ctx,GGML_TYPE_Q4_K,k,rows);
        x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,8);
        y=ggml_mul_mat(ctx,w,x);
        g=ggml_new_graph_custom(ctx,16,false);ggml_build_forward_expand(g,y);
        auto tp=ggml_threadpool_params_default(threads);pool=ggml_threadpool_new(&tp);need(pool,"threadpool");
        plan=ggml_graph_plan(g,threads,pool);work.resize(plan.work_size);plan.work_data=work.data();
    }
    ~Graph(){if(pool)ggml_threadpool_free(pool);if(ctx)ggml_free(ctx);}
    std::vector<float> result() const {
        auto *p=(const float *)y->data;return {p,p+ggml_nelements(y)};
    }
    double compute(int mode,int chunk,gfa10_stats *stats=nullptr) {
        memset(work.data(),0,work.size());
        gfa10_set(mode,chunk);
        const auto t=Clock::now();
        need(ggml_graph_compute(g,&plan)==GGML_STATUS_SUCCESS,"graph compute");
        const double elapsed=ms(t);
        auto s=gfa10_get();
        const uint64_t expected=uint64_t(w->ne[0]/256)*uint64_t(w->ne[1]);
        if(mode) {
            need(s.calls==1&&s.rows==uint64_t(w->ne[1])&&s.blocks==expected*(mode==GFA10_PACKED?8:1),"dispatch/visit count");
            need(s.uniform<=expected,"uniform count");
        } else need(s.calls==0,"stock intercepted");
        if(stats)*stats=s;
        return elapsed;
    }
};
static double median(std::array<double,3> v) {std::sort(v.begin(),v.end());return v[1];}
static int projection(const char *model,const char *cap) {
    ggml_cpu_init();
    need(gfa10_integer_audit(),"integer audit");
    const auto r=projection_range(model);
    constexpr int k=6656,rows=19968;
    std::ifstream f(std::string(cap)+"/activations.f32",std::ios::binary),q(std::string(cap)+"/activations.q8k",std::ios::binary);
    const size_t fbytes=8*k*4,qbytes=8*26*292;
    std::vector<float> x(2*8*k);
    std::vector<uint8_t> saved(2*qbytes),verify(2*qbytes);
    f.seekg(2*fbytes);q.seekg(2*qbytes);
    need(bool(f.read((char *)x.data(),2*fbytes))&&bool(q.read((char *)saved.data(),2*qbytes)),"GFA08 capture frames 2/3");
    for(int l=0;l<16;++l)quantize_row_q8_K(x.data()+l*k,verify.data()+l*26*292,k);
    need(saved==verify,"Q8_K capture mismatch");
    Graph full(k,rows,4);
    std::ifstream weights(model,std::ios::binary);weights.seekg(r.off);
    const auto read_start=Clock::now();
    need(bool(weights.read((char *)full.w->data,r.bytes)),"read projection");
    const double read_ms=ms(read_start);
    // A distinct small mixed-header matrix exercises exact general fallback
    // and the legacy packed rounding using the real activation fixture.
    {
        Graph mix(k,16,4);
        memcpy(mix.w->data,full.w->data,ggml_nbytes(mix.w));
        memcpy(mix.x->data,x.data(),fbytes);
        auto *w=(uint8_t *)mix.w->data;
        w[4]^=2;w[144+11]^=1;w[288+15]^=16;
        // Exercise zero activation blocks as well as the captured signed inputs.
        memset(mix.x->data,0,256*sizeof(float));
        mix.compute(GFA10_STOCK,0);auto stock=mix.result();
        gfa10_stats s{};mix.compute(GFA10_FOLD,32,&s);exact(stock,mix.result(),"mixed stock");
        need(s.uniform>0&&s.uniform<s.blocks,"mixed path coverage");
        mix.compute(GFA10_GENERAL,32);exact(stock,mix.result(),"general ablation");
        mix.compute(GFA10_PACKED,32);auto packed=mix.result();
        mix.compute(GFA10_FOLD_PACKED,32);exact(packed,mix.result(),"mixed packed");
    }
    // Compare only the decisive controls on the full projection. Alternate
    // order over three paired passes; both capture frames are distinct.
    const int modes[3]={GFA10_STOCK,GFA10_FOLD,GFA10_FOLD};
    const int chunks[3]={0,0,128};
    const char *labels[3]={"Stock8","FoldRange","Fold128"};
    double totals[3][3]{};
    std::array<std::vector<float>,2> ref;
    gfa10_stats stats{};
    for(int t=0;t<2;++t) {
        memcpy(full.x->data,x.data()+t*8*k,fbytes);
        full.compute(GFA10_STOCK,0);ref[t]=full.result();
    }
    for(int p=0;p<3;++p)for(int arm=0;arm<3;++arm) {
        const int id=p==0?arm:p==1?2-arm:(arm+1)%3;
        for(int t=0;t<2;++t) {
            memcpy(full.x->data,x.data()+t*8*k,fbytes);
            totals[id][p]+=full.compute(modes[id],chunks[id],id?&stats:nullptr);
            exact(ref[t],full.result(),labels[id]);
        }
    }
    const uint64_t blocks=uint64_t(rows)*26*2;
    const uint64_t uniform=stats.uniform*2; // header count is invariant across the two input frames
    printf("GFA10 | integer/mixed fallback PASS | native Q8_K PASS | full layer0 up | %lld B read %.2f ms | 4 workers\n",(long long)r.bytes,read_ms);
    for(int i=0;i<3;++i)printf("%-10s | %.3f %.3f %.3f ms / 2 frames\n",labels[i],totals[i][0],totals[i][1],totals[i][2]);
    int best=1;double speeds[3]{},mins[3]{};
    for(int id=1;id<3;++id) {
        std::array<double,3> ratio{};
        for(int p=0;p<3;++p)ratio[p]=totals[0][p]/totals[id][p];
        speeds[id]=median(ratio);mins[id]=*std::min_element(ratio.begin(),ratio.end());
        printf("%-10s | %.3fx median | %.3fx min\n",labels[id],speeds[id],*std::min_element(ratio.begin(),ratio.end()));
        const bool ok=speeds[id]>=1.10&&mins[id]>1,prev=speeds[best]>=1.10&&mins[best]>1;
        if((ok&&!prev)||(ok==prev&&speeds[id]>speeds[best]))best=id;
    }
    printf("Exact | %d/%d scores per arm | visits %llu/%llu | uniform %llu | general %llu\n",16*rows,16*rows,
        (unsigned long long)blocks,(unsigned long long)(blocks*8),(unsigned long long)uniform,(unsigned long long)(blocks-uniform));
    printf("SELECT chunk=%d speedup=%.3f min=%.3f\n",chunks[best],speeds[best],mins[best]);
    return 0;
}
static void quiet(enum ggml_log_level level,const char *msg,void *) {
    if(level>=GGML_LOG_LEVEL_WARN)fputs(msg,stderr);
}
struct Round {
    std::vector<llama_token> ids; std::vector<float> logits;
    gfa10_stats stats{};double sec=0,cpu=0;long faults=0;
};
static double cpu(const rusage& r){return r.ru_utime.tv_sec+r.ru_utime.tv_usec/1e6+r.ru_stime.tv_sec+r.ru_stime.tv_usec/1e6;}
static Round decode(llama_context *ctx,const llama_vocab *vocab,const std::array<llama_token,8>& input,int t,int mode,int chunk) {
    auto b=llama_batch_init(8,0,1);
    b.n_tokens=8;
    for(int l=0;l<8;++l){b.token[l]=input[l];b.pos[l]=t;b.n_seq_id[l]=1;b.seq_id[l][0]=l;b.logits[l]=true;}
    Round r;gfa10_set(mode,chunk);
    rusage r0{},r1{};getrusage(RUSAGE_SELF,&r0);
    auto start=Clock::now();
    need(llama_decode(ctx,b)==0,"decode");llama_synchronize(ctx);
    const int n=llama_vocab_n_tokens(vocab);
    for(int l=0;l<8;++l){const float *p=llama_get_logits_ith(ctx,l);need(p,"logits");r.ids.push_back(llama_token(std::max_element(p,p+n)-p));}
    r.sec=ms(start)/1000.0;getrusage(RUSAGE_SELF,&r1);
    r.cpu=cpu(r1)-cpu(r0);r.faults=r1.ru_majflt-r0.ru_majflt;r.stats=gfa10_get();
    for(int l=0;l<8;++l) {
        const float *p=llama_get_logits_ith(ctx,l);r.logits.insert(r.logits.end(),p,p+n);
        need(llama_memory_seq_pos_max(llama_get_memory(ctx),l)==t,"sequence position");
    }
    llama_batch_free(b);
    return r;
}
static int native(const char *path,int chunk,int steps,bool reverse) {
    need(steps>=1&&steps<=4,"steps");
    need(chunk==0||chunk==128,"chunk");
    llama_log_set(quiet,nullptr);
    ggml_backend_load_all();llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;mp.load_mode=LLAMA_LOAD_MODE_MMAP;mp.use_extra_bufts=false;
    auto *model=llama_model_load_from_file(path,mp);need(model,"model load");
    const auto *vocab=llama_model_get_vocab(model);
    const char *text[8]={"The","She","A","We","Fresh","Moon","Write","Hello"};
    std::array<llama_token,8> input{};
    for(int l=0;l<8;++l){llama_token buf[16];const int n=llama_tokenize(vocab,text[l],strlen(text[l]),buf,16,false,false);need(n>0&&n<=16,"tokenize");input[l]=buf[0];}
    auto cp=llama_context_default_params();cp.n_ctx=256;cp.n_batch=8;cp.n_ubatch=8;cp.n_seq_max=8;
    cp.n_threads=cp.n_threads_batch=4;cp.offload_kqv=false;
    auto *stock=llama_init_from_model(model,cp);need(stock,"stock context");
    auto *fold=llama_init_from_model(model,cp);need(fold,"fold context");
    double ssec=0,fsec=0;uint64_t visits=0,uniform=0,calls=0,logs=0,decisions=0;
    bool every=true;
    for(int t=0;t<steps;++t) {
        Round s,c;
        const bool fold_first=(t%2!=0)^reverse;
        if(!fold_first){s=decode(stock,vocab,input,t,GFA10_STOCK,chunk);c=decode(fold,vocab,input,t,GFA10_FOLD,chunk);}
        else {c=decode(fold,vocab,input,t,GFA10_FOLD,chunk);s=decode(stock,vocab,input,t,GFA10_STOCK,chunk);}
        need(s.stats.calls==0&&c.stats.calls>0&&c.stats.blocks>0&&c.stats.uniform<=c.stats.blocks,"native dispatch");
        exact(s.logits,c.logits,"native stock");need(s.ids==c.ids,"native IDs");
        ssec+=s.sec;fsec+=c.sec;visits+=c.stats.blocks;uniform+=c.stats.uniform;calls+=c.stats.calls;logs+=s.logits.size();
        decisions+=8;every&=c.sec<s.sec;
        printf("Round %d | %s first | Stock %.3fs | Fold %.3fs | %.3fx | exact %zu | visits %llu | CPU %.2f/%.2fs | faults %ld/%ld\n",
            t+1,fold_first?"Fold":"Stock",s.sec,c.sec,s.sec/c.sec,s.logits.size(),(unsigned long long)c.stats.blocks,s.cpu,c.cpu,s.faults,c.faults);
        fflush(stdout);
        bool stop=false;for(int l=0;l<8;++l){input[l]=s.ids[l];stop|=llama_vocab_is_eog(vocab,input[l]);}
        if(stop){printf("EOG | matching stop, ending fixture\n");break;}
    }
    printf("Stock8 | %.4f aggregate tok/s | %.4f per stream | %.3fs\n",decisions/ssec,decisions/8.0/ssec,ssec);
    printf("FoldStock | %.4f aggregate tok/s | %.4f per stream | %.3fs | %.3fx Stock8\n",decisions/fsec,decisions/8.0/fsec,fsec,ssec/fsec);
    struct stat st{};
    if(!stat(path,&st)&&st.st_size==15686273440LL)printf("Glimmer inventory coverage | calls %llu/%llu | blocks %llu/%llu | %s\n",
        (unsigned long long)calls,(unsigned long long)(417*decisions/8),(unsigned long long)visits,
        (unsigned long long)(103549056ULL*decisions/8),(calls==417*decisions/8&&visits==103549056ULL*decisions/8)?"FULL":"PARTIAL");
    printf("PASS | exact %llu IDs / %llu logits | %llu native calls | %llu logical visits vs %llu independent | %.2f%% uniform | %s | eight-stream only\n",
        (unsigned long long)decisions,(unsigned long long)logs,(unsigned long long)calls,(unsigned long long)visits,
        (unsigned long long)(8*visits),100.0*uniform/visits,(every&&decisions>=16&&ssec/fsec>=1.10)?"speed gate PASS":"speed gate not met");
    llama_free(fold);llama_free(stock);llama_model_free(model);llama_backend_free();
    return 0;
}
int main(int argc,char **argv) {
    try {
        if(argc==4&&std::string(argv[1])=="projection")return projection(argv[2],argv[3]);
        if(argc==6&&std::string(argv[1])=="native"){need(std::string(argv[5])=="stock-first"||std::string(argv[5])=="fold-first","order");return native(argv[2],std::stoi(argv[3]),std::stoi(argv[4]),std::string(argv[5])=="fold-first");}
        fprintf(stderr,"Usage: gfa10 projection MODEL CAPTURE | native MODEL CHUNK STEPS ORDER\n");return 2;
    }catch(const std::exception &e){fprintf(stderr,"GFA10 FAIL | %s\n",e.what());return 1;}
}
