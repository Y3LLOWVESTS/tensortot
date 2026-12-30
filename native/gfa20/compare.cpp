#include "batch.h"
#include "audit.hpp"
#include <immintrin.h>
#include <cstdlib>
#include <sys/sysctl.h>

#include "screen.hpp"
extern "C" size_t draft24(const int32_t*,size_t,const int32_t*,size_t,int32_t*,size_t,size_t);
static unsigned ceiling20;
extern "C" size_t next_plan(const int32_t *,size_t,int32_t *,size_t,int,size_t);

static void boundary20(const char *phase){
    try { guard(); }
    catch(const std::exception &){std::cerr<<"GFA20-24 phase="<<phase<<"\n";throw;}
}

struct Counts {
    uint64_t calls=0,bytes=0,folds=0,reused=0,packed=0;
    Counts(){
        calls=t13_calls();bytes=t13_bytes();folds=t13_folds();
        reused=next_reuses();packed=next_packs();
    }
};

// Use a conservative fraction of reported system headroom, never wired
// memory. An unavailable measurement disables retention. The usual GFA13
// disk, swap and pressure guards still run before every model pass.
static unsigned budget(int flags){
    if(!(flags&TT_CACHE))return 0;
    uint64_t ram=0;
    size_t size=sizeof ram;
    if(sysctlbyname("hw.memsize",&ram,&size,nullptr,0))return 0;
    FILE *m=popen("/usr/bin/memory_pressure -Q","r");
    if(!m)return 0;
    char line[256];int pct=-1;
    while(fgets(line,sizeof line,m))
        if(sscanf(line,"System-wide memory free percentage: %d",&pct)==1)break;
    if(pclose(m)||pct<=22||pct>100)return 0;
    uint64_t slots=(ram/(6u<<20))*uint64_t(pct-22)/400;
    const unsigned ceiling=ceiling20;
    return unsigned(std::min<uint64_t>(ceiling,slots));
}
struct Session {
    explicit Session(int flags){tt_open(budget(flags));}
    ~Session(){tt_close();}
};

// Carry each SIMD lane's first maximum and resolve global ties by index.
// Scan every logit. The evidence path rechecks finiteness and the winner.
static llama_token simd_pick(const float *scores){
    static_assert(Qwen::nv%8==0,"complete vectors");
    __m256 best=_mm256_loadu_ps(scores);
    __m256i index=_mm256_setr_epi32(0,1,2,3,4,5,6,7),at=index;
    for(int i=8;i<Qwen::nv;i+=8){
        at=_mm256_add_epi32(at,_mm256_set1_epi32(8));
        __m256 x=_mm256_loadu_ps(scores+i);
        __m256 gt=_mm256_cmp_ps(x,best,_CMP_GT_OQ);
        index=_mm256_blendv_epi8(index,at,_mm256_castps_si256(gt));
        best=_mm256_blendv_ps(best,x,gt);
    }
    int ids[8];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ids),index);
    int id=ids[0];
    for(int i=1;i<8;i++){
        int j=ids[i];
        if(scores[j]>scores[id]||(scores[j]==scores[id]&&j<id))id=j;
    }
    return id;
}

int main(int argc,char **argv){
    try{
        if(argc==4 && std::string(argv[1])=="screen")return screen(argv[2],argv[3]);
        check(argc==16,"MODEL FIXTURE LIMIT CAP WIDTH FLAGS DYNAMIC ROUNDS OUT SAVE REF ANCHOR SLOTS KERNEL PROBE");
        ceiling20=std::stoul(argv[13]);
        const int kernel=std::stoi(argv[14]);
        check(ceiling20<=64 && kernel>=0 && kernel<=3,"cache/kernel");
        const int limit=std::stoi(argv[3]),cap=std::stoi(argv[4]),width=std::stoi(argv[5]);
        const int flags=std::stoi(argv[6]),dynamic=std::stoi(argv[7]),maxrounds=std::stoi(argv[8]);
        const std::string dir=argv[9];
        check(limit>=1&&limit<=512&&(cap==64||cap==128||cap==256||cap==384||cap==512)&&width>=1&&width<=cap,"limits");
        check(flags>=0&&flags<=63&&(dynamic>=0&&dynamic<=2)&&maxrounds>=1&&maxrounds<=256,"settings");
        next_config(flags);
        configure20(kernel,std::stoi(argv[15])?(dir+"/sample.dat").c_str():nullptr);
        std::cout<<std::unitbuf;
        Qwen e(argv[1],argv[2],limit,cap);
        Binding bound(argv[1],e.nv);
        Tokens prior_text;
        auto fit=us();
        if(dynamic==2){
            const char *path=std::getenv("GFA_PRIOR");check(path,"prior path");
            std::ifstream f(path);
            check(bool(f),"frozen draft text");
            std::ostringstream buf;buf<<f.rdbuf();const auto text=buf.str();
            prior_text.resize(8192);
            const int n=llama_tokenize(e.v,text.data(),int(text.size()),prior_text.data(),8192,false,false);
            check(n>0 && n<=8192,"prior length");prior_text.resize(n);
        }
        auto prep=us()-fit;
        const bool save=std::stoi(argv[10])!=0;
        std::ofstream raw;
        if(save){
            raw.open(dir+"/ref.f32",std::ios::binary);
            check(bool(raw),"open control file");
        }
        std::vector<std::unique_ptr<Reference>> refs;
        for(int j=11;j<=12;j++)if(std::string(argv[j])!="-")
            refs.emplace_back(new Reference(argv[j],e.prompt));
        std::ofstream logs(dir+"/rounds.tsv"),scores(dir+"/scores.tsv"),inputs(dir+"/prompt.ids");
        check(logs&&scores&&inputs,"output files");
        for(auto token:e.prompt)inputs<<token<<'\n';
        inputs.close();check(bool(inputs),"prompt write");
        logs<<"round\tevaluated\tcommitted\taccepted\tdecode_us\tread_B\tlogical_B\treused\tpacked\tstream_B\tcache_B\tcache_slots\tdots\tsaved\tqkv\tjobs\tfirst_wait_us\n";
        Tokens history=e.prompt;history.reserve(history.size()+limit);
        const auto memory=llama_get_memory(e.ctx);
        Tokens prefix(history.begin(),history.end()-1);
        boundary20("model setup");const auto ts=us();
        Session session(flags);
        e.feed(prefix,0,false);
        const auto prefill=us()-ts+prep;
        bound.coverage(0,0);
        check(llama_memory_seq_pos_max(memory,0)==int(prefix.size())-1,"prefill KV");
        const auto initial=tt_counters();
        check(initial.streamed==bound.bytes&&!initial.served,"prefill byte accounting");
        int peak_width=0;
        int used=0,rounds=0,accepted=0,offered=0;
        size_t last_reject=0;
        long long total=0,first=0,read_bytes=0,reuses=0,packs=0;
        bool stop=false;
        while(used<limit&&!stop&&rounds<maxrounds){
            boundary20(rounds?"decode":"prefill");
            const Counts before;
            const auto rd=reads(),start=us();
            const auto prior=tt_counters();
            tt_decode(budget(flags));
            int pos=int(history.size())-1;
            Tokens p(std::min(limit-used,width));
            size_t n=dynamic==2?draft24(history.data(),history.size(),prior_text.data(),prior_text.size(),p.data(),p.size(),last_reject):
                next_plan(history.data(),history.size(),p.data(),p.size(),dynamic,last_reject);
            check(n>=1&&n<=p.size(),"proposal length");p.resize(n);
            check(p.front()==history.back(),"pending token");
            peak_width=std::max(peak_width,int(p.size()));
            e.feed(p,pos,true);
            int take=0,hit=0;
            last_reject=0;
            for(int j=0;j<int(p.size());j++){
                const auto id=(flags&TT_FLOW)?simd_pick(e.scores(j)):e.pick(j);++take;history.push_back(id);
                if(llama_vocab_is_eog(e.v,id)){stop=true;break;}
                if(j+1<int(p.size())){
                    if(p[j+1]!=id){last_reject=take;break;}
                    ++hit;
                }
            }
            if(take<int(p.size()))check(llama_memory_seq_rm(memory,0,pos+take,-1),"KV rollback");
            check(llama_memory_seq_pos_max(memory,0)==pos+take-1,"KV position");
            const auto elapsed=us()-start,rb=reads();
            const Counts after;
            const auto now=tt_counters();
            check((now.streamed-prior.streamed)+(now.served-prior.served)==bound.bytes,"decode byte accounting");
            check(now.saved-prior.saved<=now.dots-prior.dots,"activation accounting");
            bound.coverage(before.calls,before.bytes);
            const auto shared=after.reused-before.reused,quad=after.packed-before.packed;
            check(after.folds-before.folds==uint64_t(p.size()>=8?bound.q4:0),"Q4 coverage");
            check(quad==uint64_t((flags&NEXT_PACK)&&p.size()>=4?bound.q6:0),"Q6 coverage");
            const auto bytes=(rb>=rd&&rd>=0)?rb-rd:-1;
            read_bytes=(read_bytes<0||bytes<0)?-1:read_bytes+bytes;
            total+=elapsed;reuses+=shared;packs+=quad;
            if(!rounds)first=elapsed;
            ++rounds;accepted+=hit;offered+=int(p.size())-1;
            for(int j=0;j<take;j++){
                auto id=history[pos+1+j];
                const float *row=e.scores(j);
                check(std::all_of(row,row+Qwen::nv,[](float x){return std::isfinite(x);}),"nonfinite logit");
                if(flags&TT_FLOW)check(id==e.pick(j),"SIMD winner");
                scores<<used+j+1<<'\t'<<id<<'\n';
                if(save)raw.write(reinterpret_cast<const char*>(row),Qwen::nv*sizeof(float));
                for(auto &ref:refs)ref->add(used+j,id,row);
            }
            used+=take;
            logs<<rounds<<'\t'<<p.size()<<'\t'<<take<<'\t'<<hit<<'\t'<<elapsed<<'\t'<<bytes
                <<'\t'<<after.bytes-before.bytes<<'\t'<<shared<<'\t'<<quad
                <<'\t'<<now.streamed-prior.streamed<<'\t'<<now.served-prior.served
                <<'\t'<<now.slots<<'\t'<<now.dots-prior.dots<<'\t'<<now.saved-prior.saved
                <<'\t'<<now.qkv-prior.qkv<<'\t'<<now.jobs-prior.jobs
                <<'\t'<<now.first_wait_us-prior.first_wait_us<<'\n';
            logs.flush();scores.flush();check(logs&&scores,"write evidence");
            std::cout<<"round="<<rounds<<" committed="<<used<<"/"<<limit<<'\n';
        }
        boundary20("final decode");
        check(finish20(),"sample flush");
        if(save){raw.close();check(bool(raw),"control write");}
        const char *end=stop?"eog":used==limit?"limit":"partial";
        check(total>0&&prefill>0&&used>0,"empty timing");
        const auto done=tt_counters();
        const uint64_t dots=done.dots-initial.dots,saved=done.saved-initial.saved;
        check(dots>0&&saved<=dots,"dot totals");
        struct rusage info{};
        check(getrusage(RUSAGE_SELF,&info)==0,"rss");
        std::ofstream result(dir+"/result.tsv");
        result<<end<<'\t'<<used<<'\t'<<total<<'\t'<<prefill<<'\t'<<first<<'\t'<<rounds<<'\t'
              <<accepted<<'\t'<<offered<<'\t'<<read_bytes<<'\t'<<reuses<<'\t'<<packs
              <<'\t'<<peak_width<<'\t'<<dots<<'\t'<<saved<<'\t'<<done.streamed-initial.streamed
              <<'\t'<<done.served<<'\t'<<initial.slots<<'\t'<<done.slots<<'\t'<<info.ru_maxrss
              <<'\t'<<done.qkv-initial.qkv<<'\t'<<done.jobs-initial.jobs
              <<'\t'<<done.first_wait_us-initial.first_wait_us<<'\n';
        result.close();check(bool(result),"write summary");
        std::ofstream line(dir+"/line.txt"),detail(dir+"/compare.tsv");
        detail<<"reference\tstatus\toverlap\tids\tfirst_id_diff\tvectors\texact\tmax_abs\trms\n";
        line<<end<<" "<<used<<"t "<<std::fixed<<std::setprecision(4)
            <<used*1e6/total<<" t/s "<<std::setprecision(3)<<used*1e6/(total+prefill)<<" incl"
            <<" p="<<rounds<<" w="<<peak_width<<" hit="<<accepted<<"/"<<offered;
        if(refs.empty())line<<" control";
        for(size_t j=0;j<refs.size();j++)refs[j]->report(line,detail,end,used,total,prefill,j==0);
        line<<std::fixed<<std::setprecision(2);
        if(flags&NEXT_REUSE)line<<" gate="<<reuses;
        if(flags&NEXT_PACK)line<<" q6="<<packs;
        if(flags&TT_FIELD)line<<" saved="<<saved<<"/"<<dots;
        if(flags&TT_CACHE)line<<" cache="<<initial.slots*6<<"->"<<done.slots*6
                              <<"MiB served="<<done.served/1048576.0<<"MiB";
        if(flags&TT_FLOW)line<<" qkv="<<done.qkv-initial.qkv<<" jobs="<<done.jobs-initial.jobs;
        {
            line<<" kernel="<<kernel<<" wait="<<(done.first_wait_us-initial.first_wait_us)/1e6<<"s";
            if(read_bytes>=0)line<<" read="<<read_bytes/1e9<<"GB";
            line<<" rss="<<info.ru_maxrss/1048576<<"MiB";
        }
        line<<'\n';line.close();detail.close();check(line&&detail,"summary write");
        return 0;
    }catch(const std::exception &ex){fprintf(stderr,"Inference stopped: %s\n",ex.what());return 1;}
}
