// Full greedy continuations. Only the committed prefix is visible to the Rust proposer.
// Compare against the saved stock prefix and, separately, the first full target replay.
static bool extended(Engine &e,const std::vector<float> &ref){
    auto mem=llama_get_memory(e.ctx);int prefix=int(e.prompt.size())-1;
    const size_t steps=ref.size()/e.nv;
    std::vector<float> first;Tokens ids;
    bool clean=true;
    for(int width:{24,16,8,1}){
        if(width!=24)check(llama_memory_seq_rm(mem,0,prefix,-1)&&llama_memory_seq_pos_max(mem,0)==prefix-1,"restore");
        const int limit=width==1?int(steps):width==16?16:24;
        Tokens h=e.prompt;int done=0,rounds=0,accepted=0;int64_t sum=0;
        size_t stock_eq=0,pair_eq=0;int stock_ids=0,pair_ids=0;bool stop=false;
        while(done<limit&&!stop){
            guard();
            const auto before=t12_calls(),off=t12_bytes();
            auto rd=reads(),t=us();int pos=int(h.size())-1;
            Tokens p(std::min(width,limit-done));p.resize(t12_propose(h.data(),h.size(),p.data(),p.size()));
            check(!p.empty()&&p[0]==h.back(),"draft");
            e.feed(p,pos,true);
            int take=0;
            for(int j=0;j<int(p.size());++j){
                auto id=e.pick(j);h.push_back(id);++take;
                if(llama_vocab_is_eog(e.v,id)){stop=true;break;}
                if(j+1<int(p.size())){if(p[j+1]!=id)break;++accepted;}
            }
            if(take<int(p.size()))check(llama_memory_seq_rm(mem,0,pos+take,-1),"trim");
            check(llama_memory_seq_pos_max(mem,0)==pos+take-1,"KV position");
            auto dt=us()-t,r=reads();sum+=dt;++rounds;
            check(t12_calls()-before==417&&t12_bytes()-off==14911064064ULL,"incomplete traversal");
            for(int j=0;j<take;++j){
                int seq=done+j;auto y=e.scores(j);auto id=h[pos+1+j];
                check(std::all_of(y,y+e.nv,[](float v){return std::isfinite(v);}),"invalid logit");
                if(seq<int(steps)){
                    auto a=ref.data()+seq*e.nv;stock_ids+=id==std::max_element(a,a+e.nv)-a;
                    for(int i=0;i<e.nv;++i)stock_eq+=!memcmp(a+i,y+i,4);
                }
                if(width==24){first.insert(first.end(),y,y+e.nv);ids.push_back(id);}
                else if(seq<int(ids.size())){
                    pair_ids+=id==ids[seq];
                    auto a=first.data()+seq*e.nv;
                    for(int i=0;i<e.nv;++i)pair_eq+=!memcmp(a+i,y+i,4);
                }
            }
            done+=take;
            printf("w%d round=%d evaluated=%zu committed=%d us=%lld read_B=%lld calls=417 weights_B=14911064064\n",width,rounds,p.size(),take,(long long)dt,(long long)(r<0||rd<0?-1:r-rd));fflush(stdout);
            if(rounds>=4&&done<limit){puts("low acceptance, ending bounded arm");break;}
        }
        int compared=std::min(done,int(steps));
        bool ok=stock_ids==compared&&stock_eq==size_t(compared)*e.nv&&
                (width==24||(pair_ids==done&&pair_eq==size_t(done)*e.nv));
        printf("w%d decisions=%d rounds=%d accepted=%d decode_us=%lld tok_s=%.6f stock_ids=%d/%d stock_logits=%zu/%d",width,done,rounds,accepted,(long long)sum,done*1e6/sum,stock_ids,compared,stock_eq,compared*e.nv);
        if(width!=24)printf(" vs24_ids=%d/%d vs24_logits=%zu/%d",pair_ids,done,pair_eq,done*e.nv);
        printf(" %s\n",ok?"MATCH_CHECKED":"MISMATCH");fflush(stdout);clean&=ok;
    }
    return clean;
}
