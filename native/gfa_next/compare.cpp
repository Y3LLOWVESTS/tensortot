#include "engine.hpp"
#include <CommonCrypto/CommonDigest.h>
#include <iomanip>
#include <sstream>
#include <iostream>

#ifndef NEXT_STOCK
extern "C" size_t next_plan(const int32_t *,size_t,int32_t *,size_t,int,size_t);
#endif

struct Counts {
    uint64_t calls=0,bytes=0,folds=0,reused=0,packed=0;
    Counts(){
#ifndef NEXT_STOCK
        calls=t13_calls();bytes=t13_bytes();folds=t13_folds();
        reused=next_reuses();packed=next_packs();
#endif
    }
};

static std::string digest(const float *p){
    check(std::all_of(p,p+Qwen::nv,[](float x){return std::isfinite(x);}),"nonfinite logits");
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(p,Qwen::nv*sizeof(float),hash);
    std::ostringstream s;s<<std::hex<<std::setfill('0');
    for(auto byte:hash)s<<std::setw(2)<<unsigned(byte);
    return s.str();
}

int main(int argc,char **argv){
    try{
        check(argc==10,"MODEL FIXTURE LIMIT CAP WIDTH FLAGS DYNAMIC ROUNDS OUT");
        const int limit=std::stoi(argv[3]),cap=std::stoi(argv[4]),width=std::stoi(argv[5]);
        const int flags=std::stoi(argv[6]),dynamic=std::stoi(argv[7]),maxrounds=std::stoi(argv[8]);
        const std::string dir=argv[9];
        check(limit>=1&&limit<=256&&(cap==64||cap==256)&&width>=1&&width<=cap,"limits");
        check(flags>=0&&flags<=7&&(dynamic==0||dynamic==1)&&maxrounds>=1&&maxrounds<=256,"settings");
#ifdef NEXT_STOCK
        check(width==1&&!flags&&!dynamic,"stock must be serial");
#else
        next_config(flags);
#endif
        std::cout<<std::unitbuf;
        Qwen e(argv[1],argv[2],limit,cap);
        Binding bound(argv[1],e.nv);
        std::ofstream logs(dir+"/rounds.tsv"),scores(dir+"/scores.tsv"),inputs(dir+"/prompt.ids");
        check(logs&&scores&&inputs,"output files");
        for(auto token:e.prompt)inputs<<token<<'\n';
        inputs.close();check(bool(inputs),"prompt write");
        logs<<"round\tevaluated\tcommitted\taccepted\tdecode_us\tread_B\tlogical_B\treused\tpacked\n";
        Tokens history=e.prompt;history.reserve(history.size()+limit);
        const auto memory=llama_get_memory(e.ctx);
        Tokens prefix(history.begin(),history.end()-1);
        guard();const auto ts=us();
        e.feed(prefix,0,false);
        const auto prefill=us()-ts;
        bound.coverage(0,0);
        check(llama_memory_seq_pos_max(memory,0)==int(prefix.size())-1,"prefill KV");
        int used=0,rounds=0,accepted=0,offered=0;
        size_t last_reject=0;
        long long total=0,first=0,read_bytes=0,reuses=0,packs=0;
        bool stop=false;
        while(used<limit&&!stop&&rounds<maxrounds){
            guard();
            const Counts before;
            const auto rd=reads(),start=us();
            int pos=int(history.size())-1;
            Tokens p(std::min(limit-used,width));
#ifdef NEXT_STOCK
            p[0]=history.back();
#else
            size_t n=next_plan(history.data(),history.size(),p.data(),p.size(),dynamic,last_reject);
            check(n>=1&&n<=p.size(),"proposal length");p.resize(n);
#endif
            check(p.front()==history.back(),"pending token");
            e.feed(p,pos,true);
            int take=0,hit=0;
            last_reject=0;
            for(int j=0;j<int(p.size());j++){
                const auto id=e.pick(j);++take;history.push_back(id);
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
            bound.coverage(before.calls,before.bytes);
            const auto shared=after.reused-before.reused,quad=after.packed-before.packed;
            check(after.folds-before.folds==uint64_t(p.size()>=8?bound.q4:0),"Q4 coverage");
            check(quad==uint64_t((flags&NEXT_PACK)&&p.size()>=4?bound.q6:0),"Q6 coverage");
            const auto bytes=(rb>=rd&&rd>=0)?rb-rd:-1;
            read_bytes=(read_bytes<0||bytes<0)?-1:read_bytes+bytes;
            total+=elapsed;reuses+=shared;packs+=quad;
            if(!rounds)first=elapsed;
            ++rounds;accepted+=hit;offered+=int(p.size())-1;
            for(int j=0;j<take;j++)
                scores<<used+j+1<<'\t'<<history[pos+1+j]<<'\t'<<digest(e.scores(j))<<'\n';
            used+=take;
            logs<<rounds<<'\t'<<p.size()<<'\t'<<take<<'\t'<<hit<<'\t'<<elapsed<<'\t'<<bytes
                <<'\t'<<after.bytes-before.bytes<<'\t'<<shared<<'\t'<<quad<<'\n';
            logs.flush();scores.flush();check(logs&&scores,"write evidence");
            std::cout<<"round="<<rounds<<" verified="<<take<<"/"<<p.size()<<" total="<<used<<'/'<<limit
                     <<" decode_us="<<elapsed<<'\n';
        }
        const char *end=stop?"eog":used==limit?"limit":"partial";
        check(total>0&&used>0,"empty timing");
        std::ofstream result(dir+"/result.tsv");
        result<<end<<'\t'<<used<<'\t'<<total<<'\t'<<prefill<<'\t'<<first<<'\t'<<rounds<<'\t'
              <<accepted<<'\t'<<offered<<'\t'<<read_bytes<<'\t'<<reuses<<'\t'<<packs<<'\n';
        result.close();check(bool(result),"write summary");
        return 0;
    }catch(const std::exception &ex){fprintf(stderr,"Inference stopped: %s\n",ex.what());return 1;}
}
