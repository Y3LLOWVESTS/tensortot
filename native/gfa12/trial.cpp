#include "common.hpp"
#include "stream.h"
extern "C" size_t t12_propose(const int32_t*,size_t,int32_t*,size_t);

static int bind_model(const char *path){
    int fd=open(path,O_RDONLY);
    check(fd>=0&&fcntl(fd,F_NOCACHE,1)==0,"read-only model");
    auto *g=gguf_init_from_file(path,{true,nullptr});check(g,"directory");
    t12_init(fd);int count=0;
    for(int i=0;i<gguf_get_n_tensors(g);++i){
        if(gguf_get_tensor_type(g,i)!=GGML_TYPE_Q4_K)continue;
        auto ne=gguf_get_tensor_ne(g,i);auto len=gguf_get_tensor_size(g,i);
        auto off=gguf_get_data_offset(g)+gguf_get_tensor_offset(g,i);
        check(ne[0]>0&&ne[0]<=32768&&ne[0]%256==0&&ne[1]>0&&ne[1]<=202048&&
              ne[2]==1&&ne[3]==1&&len==size_t(ne[0]/256*144*ne[1])&&off<=15686273440ULL-len,"tensor range");
        t12_add(gguf_get_tensor_name(g,i),off,int(ne[0]),int(ne[1]));++count;
    }
    check(count==418,"expected Glimmer inventory");gguf_free(g);return fd;
}
static bool arm(Engine &e,int width,const std::vector<float>& ref){
    const int n=int(ref.size()/e.nv);
    Tokens h=e.prompt;int used=0,rounds=0,accept=0,offered=0;
    size_t equal=0;int ids=0;int64_t total=0;bool stopped=false;
    auto mem=llama_get_memory(e.ctx);
    while(used<n&&!stopped){
        guard();
        const auto before=t12_calls(),startbytes=t12_bytes();
        auto r=reads(),t=us();int pos=int(h.size())-1;
        Tokens p(width);p.resize(t12_propose(h.data(),h.size(),p.data(),width));
        check(!p.empty()&&p[0]==h.back(),"proposal");
        e.feed(p,pos,true);++rounds;int take=0;
        offered+=int(p.size())-1;
        for(int i=0;i<int(p.size());++i){
            auto id=e.pick(i);h.push_back(id);++take;
            if(llama_vocab_is_eog(e.v,id)){stopped=true;break;}
            if(i+1<int(p.size())){
                if(id!=p[i+1])break;
                if(used+take<n)++accept;
            }
        }
        const int causal=take;
        take=std::min(take,n-used);h.resize(pos+1+take);
        if(take<int(p.size()))check(llama_memory_seq_rm(mem,0,pos+take,-1),"KV trim");
        check(llama_memory_seq_pos_max(mem,0)==pos+take-1,"KV length");
        auto dt=us()-t,rb=reads();total+=dt;
        auto calls=t12_calls()-before,bytes=t12_bytes()-startbytes;
        for(int j=0;j<take;++j){
            auto a=e.scores(j),b=ref.data()+(used+j)*e.nv;
            ids+=h[pos+1+j]==std::max_element(b,b+e.nv)-b;
            for(int i=0;i<e.nv;++i)equal+=std::isfinite(a[i])&&!memcmp(a+i,b+i,4);
        }
        used+=take;
        printf("w%d round=%d evaluated=%zu causal=%d committed=%d us=%lld read_B=%lld calls=%llu weights_B=%llu cumulative_ids=%d/%d logit_bits=%zu/%d\n",width,rounds,p.size(),causal,take,(long long)dt,(long long)(rb<0||r<0?-1:rb-r),(unsigned long long)calls,(unsigned long long)bytes,ids,used,equal,used*e.nv);fflush(stdout);
        check(calls==417&&bytes==14911064064ULL,"stream coverage");
        if(ids!=used)break;
    }
    bool ok=used==n&&ids==n&&equal==ref.size();
    printf("w%d decisions=%d rounds=%d accepted_used=%d offered=%d decode_us=%lld tok_s=%.6f %s\n",width,used,rounds,accept,offered,(long long)total,used*1e6/total,ok?"EXACT":"UNQUALIFIED");fflush(stdout);
    return ok;
}
#include "extended.inc"
int main(int argc,char **argv){
    try{
        check(argc==5,"trial MODEL FIXTURE REFERENCE WIDTH");
        std::ifstream in(argv[3],std::ios::binary|std::ios::ate);
        int64_t size=in.tellg();check(size>0&&size%(202048*4)==0&&size<=32*202048*4,"reference size");
        std::vector<float> ref(size/4);in.seekg(0);check(bool(in.read((char*)ref.data(),size)),"reference read");
        bool full=std::string(argv[4])=="extended";int w=full?24:std::stoi(argv[4]);check(w==1||w==8||w==16||w==24,"width");
        Engine e(argv[1],argv[2]);int fd=bind_model(argv[1]);
        e.prefill();
        printf("prefill calls=%llu weights_B=%llu\n",(unsigned long long)t12_calls(),(unsigned long long)t12_bytes());fflush(stdout);
        check(t12_calls()==417,"prefill coverage");
        if(full){bool ok=extended(e,ref);close(fd);return ok?0:3;}
        bool ok=arm(e,w,ref);
        if(w!=1){
            auto mem=llama_get_memory(e.ctx);
            int offset=int(e.prompt.size())-1;
            check(llama_memory_seq_rm(mem,0,offset,-1)&&llama_memory_seq_pos_max(mem,0)==offset-1,"prefix restore");
            if(w==24){
                ok=arm(e,16,ref)&&ok;
                check(llama_memory_seq_rm(mem,0,offset,-1)&&llama_memory_seq_pos_max(mem,0)==offset-1,"second prefix restore");
            }
            ok=arm(e,1,ref)&&ok;
        }
        close(fd);return ok?0:3;
    }catch(const std::exception &ex){fprintf(stderr,"trial error %s\n",ex.what());return 1;}
}
