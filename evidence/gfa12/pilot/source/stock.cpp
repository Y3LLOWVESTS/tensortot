#include "common.hpp"
int main(int argc,char **argv){
    try{
        check(argc==5,"stock MODEL FIXTURE N OUT");
        int n=std::stoi(argv[3]);check(n>=1&&n<=32,"decision limit");
        Engine e(argv[1],argv[2]);auto h=e.prompt;
        std::ofstream f(argv[4],std::ios::binary);check(bool(f),"reference file");
        e.prefill();int64_t sum=0;int done=0;
        for(int i=0;i<n;++i){
            guard();auto r=reads(),t=us();
            e.feed({h.back()},int(h.size())-1,true);auto id=e.pick(0);
            auto dt=us()-t,rb=reads();sum+=dt;++done;h.push_back(id);
            auto p=e.scores(0);check(std::all_of(p,p+e.nv,[](float x){return std::isfinite(x);}),"logits");
            f.write((const char*)p,4*e.nv);f.flush();check(bool(f),"write reference");
            printf("stock step=%d id=%d us=%lld read_B=%lld\n",i+1,id,(long long)dt,(long long)(r<0||rb<0?-1:rb-r));fflush(stdout);
            if(llama_vocab_is_eog(e.v,id))break;
        }
        printf("stock decisions=%d decode_us=%lld tok_s=%.6f\n",done,(long long)sum,done*1e6/sum);
    }catch(const std::exception& ex){fprintf(stderr,"stock error %s\n",ex.what());return 1;}
}
