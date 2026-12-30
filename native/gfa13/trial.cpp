#include "common.hpp"
#include "stream.h"

extern "C" size_t t12_propose(const int32_t *,size_t,int32_t *,size_t);

struct Binding {
    int fd;
    int q4=0, q6=0;
    uint64_t bytes=0;
    explicit Binding(const char *path,int nv) {
        const bool disk=nv==151936;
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
                  ne[1]>0 && ne[1]<=151936 && ne[2]==1 && ne[3]==1 &&
                  len==ne[0]/256*block*ne[1] && off<=uint64_t(st.st_size) &&
                  len<=uint64_t(st.st_size)-off,"tensor range");
            t13_add(name,off,int(ne[0]),int(ne[1]),int(type));
            bytes+=len;
            if(type==GGML_TYPE_Q4_K)++q4;else ++q6;
        }
        gguf_free(g);
        check(q4==(disk?384:nv==49152?16:0) && q6==(disk?65:0),"quantization inventory");
        printf("mode=%s q4=%d q6=%d logical_B=%llu\n",disk?"stream":"resident",q4,q6,(unsigned long long)bytes);
        fflush(stdout);
    }
    void coverage(uint64_t previous,uint64_t offset)const{
        check(t13_calls()-previous==uint64_t(q4+q6) && t13_bytes()-offset==bytes,"projection coverage");
    }
    ~Binding(){close(fd);}
};

int main(int argc,char **argv){
    try {
        check(argc==5,"trial MODEL FIXTURE N OUT");
        const int limit=std::stoi(argv[3]);
        check(limit>0 && limit<=24,"length");
        Engine e(argv[1],argv[2]);
        Binding binding(argv[1],e.nv);
        std::ofstream out(argv[4],std::ios::binary);
        check(bool(out),"trial scores");
        auto mem=llama_get_memory(e.ctx);
        Tokens h=e.prompt;
        h.reserve(h.size()+limit);
        e.prefill();
        binding.coverage(0,0);
        int used=0, rounds=0, accepted=0, offered=0;
        int64_t total=0;
        bool stop=false;
        while(used<limit && !stop){
            guard();
            const auto before=t13_calls(),offset=t13_bytes(),folds=t13_folds();
            const auto rd=reads(),start=us();
            const int pos=int(h.size())-1;
            Tokens p(limit-used);
            p.resize(t12_propose(h.data(),h.size(),p.data(),p.size()));
            check(!p.empty() && p[0]==h.back(),"proposal");
            e.feed(p,pos,true);
            int take=0,hit=0;
            for(int j=0;j<int(p.size());++j){
                const auto id=e.pick(j);
                ++take;h.push_back(id);
                if(llama_vocab_is_eog(e.v,id)){stop=true;break;}
                if(j+1<int(p.size())){
                    if(id!=p[j+1])break;
                    ++hit;
                }
            }
            if(take<int(p.size()))check(llama_memory_seq_rm(mem,0,pos+take,-1),"KV trim");
            check(llama_memory_seq_pos_max(mem,0)==pos+take-1,"KV position");
            const auto dt=us()-start, rb=reads();
            binding.coverage(before,offset);
            int active=int(t13_folds()-folds);
            check(active==(p.size()>=8?binding.q4:0),"FoldPacked coverage");
            total+=dt;++rounds;accepted+=hit;offered+=int(p.size())-1;
            for(int j=0;j<take;++j){
                const float *y=e.scores(j);
                check(std::all_of(y,y+e.nv,[](float z){return std::isfinite(z);}),"nonfinite logit");
                out.write((const char*)y,e.nv*4);
            }
            out.flush();check(bool(out),"trial write");
            printf("w24 round=%d evaluated=%zu committed=%d hit=%d us=%lld read_B=%lld folds=%d ids=",
                   rounds,p.size(),take,hit,(long long)dt,(long long)(rb<0||rd<0?-1:rb-rd),active);
            for(int j=0;j<take;++j)printf("%s%d",j?",":"",h[pos+1+j]);
            puts("");fflush(stdout);
            used+=take;
        }
        printf("w24 decisions=%d rounds=%d accepted=%d offered=%d decode_us=%lld tok_s=%.6f\n",
               used,rounds,accepted,offered,(long long)total,used*1e6/total);
        return 0;
    }catch(const std::exception &ex){fprintf(stderr,"trial error %s\n",ex.what());return 1;}
}
