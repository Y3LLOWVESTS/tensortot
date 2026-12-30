// Live causal decoding on a tiny CPU model. No reference continuation enters propose().
using Tokens=std::vector<llama_token>;
static Tokens propose(const Tokens& h,int limit){
    int n=(int)h.size();Tokens p{h.back()};
    for(int k=std::min(12,n-1);k>=2;--k){
        for(int i=n-k-1;i>=0;--i)if(std::equal(h.end()-k,h.end(),h.begin()+i)){
            for(int j=i+k;(int)p.size()<limit;++j)
                p.push_back(j<n?h[j]:p[j-n+1]);
            return p;
        }
    }
    return p;
}
// An earlier request with an edited prompt is the only source of these draft tokens.
// Look for the longest matching suffix, including the end of the earlier prompt.
static Tokens borrow(const Tokens& h,const Tokens& old,int limit){
    for(int k=std::min(16,int(h.size()));k>=2;--k){
        for(int i=int(old.size())-k-1;i>=0;--i)
            if(std::equal(h.end()-k,h.end(),old.begin()+i)){
                Tokens p{h.back()};
                int end=std::min(int(old.size()),i+k+limit-1);
                p.insert(p.end(),old.begin()+i+k,old.begin()+end);
                return p;
            }
    }
    return Tokens{h.back()};
}
struct DecodeRun {Tokens ids;int calls=0,proposed=0,accepted=0,rolled=0;int64_t us=0;};
static DecodeRun generate(llama_context *ctx,const llama_vocab *v,Tokens h,int width,const Tokens *old=nullptr){
    const int n=llama_vocab_n_tokens(v);
    auto mem=llama_get_memory(ctx);llama_memory_clear(mem,true);
    auto batch=llama_batch_init(128,0,1);
    auto feed=[&](const Tokens &data,int pos,bool all){
        batch.n_tokens=int(data.size());need(batch.n_tokens<=128,"batch bound");
        for(int j=0;j<batch.n_tokens;++j){
            batch.token[j]=data[j];batch.pos[j]=pos+j;batch.n_seq_id[j]=1;
            batch.seq_id[j][0]=0;batch.logits[j]=all||j+1==batch.n_tokens;
        }
        need(!llama_decode(ctx,batch),"decode tiny");llama_synchronize(ctx);
    };
    feed(Tokens(h.begin(),h.end()-1),0,false);
    DecodeRun r;int64_t start=now_us();
    bool done=false;
    while(r.ids.size()<32&&!done){
        int pos=int(h.size())-1,limit=std::min(width,32-int(r.ids.size()));
        Tokens p=old?borrow(h,*old,limit):limit>1?propose(h,limit):Tokens{h.back()};
        feed(p,pos,true);++r.calls;r.proposed+=int(p.size())-1;
        int used=0;
        for(int j=0;j<int(p.size());++j){
            const float *s=llama_get_logits_ith(ctx,j);need(s,"tiny scores");
            auto id=llama_token(std::max_element(s,s+n)-s);need(std::isfinite(s[id]),"tiny finite");
            h.push_back(id);r.ids.push_back(id);++used;
            if(llama_vocab_is_eog(v,id)){done=true;break;}
            if(j+1<int(p.size())){
                if(id!=p[j+1])break;
                ++r.accepted;
            }
        }
        if(used<int(p.size())){
            need(llama_memory_seq_rm(mem,0,pos+used,-1),"KV rollback");++r.rolled;
        }
        need(llama_memory_seq_pos_max(mem,0)==pos+used-1,"bad KV length");
    }
    r.us=now_us()-start;llama_batch_free(batch);
    return r;
}
static void draft(const char *path,const char *log){
    struct stat st{};need(!stat(path,&st)&&st.st_size==105454432,"only the pinned SmolLM2 fixture");
    llama_log_set([](ggml_log_level lvl,const char *msg,void*){if(lvl>=GGML_LOG_LEVEL_ERROR)fputs(msg,stderr);},nullptr);
    ggml_backend_load_all();llama_backend_init();gfa10_set(GFA10_STOCK,0);
    auto mp=llama_model_default_params();mp.progress_callback=[](float,void*){return true;};mp.n_gpu_layers=0;mp.use_extra_bufts=false;mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    auto *model=llama_model_load_from_file(path,mp);need(model,"tiny model");
    auto *v=llama_model_get_vocab(model);
    auto cp=llama_context_default_params();cp.n_ctx=256;cp.n_batch=128;cp.n_ubatch=128;cp.n_seq_max=1;
    cp.n_threads=cp.n_threads_batch=4;cp.offload_kqv=false;
    auto *ctx=llama_init_from_model(model,cp);need(ctx,"tiny ctx");
    const char *names[]={"story","rename","repeat","product"};
    const char *prompts[]={
        "At the end of a long day, the fisherman pulled his boat up on the beach and found",
        "fn sum(values: &[i32]) -> i32 {\n    let mut total = 0;\n    for value in values {\n        total",
        " red blue green yellow red blue green yellow red blue green yellow red blue green yellow red blue green yellow",
        "fn product(values: &[i32]) -> i32 {\n    let mut total = 1;\n    for value in values {\n        total"};
    const char *neighbors[]={
        "At the end of a stormy day, the fisherman pulled his boat up on the beach and found",
        "fn total_sum(values: &[i32]) -> i32 {\n    let mut total = 0;\n    for value in values {\n        total"};
    std::ofstream f(log);need(bool(f),"draft record");
    f<<"task\tpass\tmethod\twidth\tdecisions\tcalls\tproposed\taccepted\trollbacks\tus\tmatching_prefix\tmatched\n";
    for(int task=0;task<4;++task){
        if(getenv("GFA11_CONTROL")&&task!=2)continue;
        const bool edit=getenv("GFA11_EDIT")!=nullptr;
        if(edit&&task!=1&&task!=3)continue;
        Tokens h(128);int m=llama_tokenize(v,prompts[task],strlen(prompts[task]),h.data(),128,true,false);
        need(m>=2&&m<=128,"tiny tokenization");h.resize(m);
        Tokens history,previous;int64_t build_us=0;
        if(task!=2){
            auto started=now_us();history.resize(128);
            const char *related=task==3?prompts[1]:neighbors[task];
            int n=llama_tokenize(v,related,strlen(related),history.data(),128,true,false);
            need(n>=2&&n<=128,"neighbor tokenization");history.resize(n);
            auto old=generate(ctx,v,history,1);
            history.insert(history.end(),old.ids.begin(),old.ids.end());previous=old.ids;
            build_us=now_us()-started;
        }
        const int arms=edit?3:task==2?3:4;
        int64_t us[4]{};int passed[4]{},total[4]{},calls[4]{},accept[4]{},offered[4]{};
        int widths[]={1,8,16,8};const char *method[]={"stock","suffix","suffix","neighbor"};
        if(edit){method[1]=method[2]="neighbor";}
        Tokens anchor;
        for(int pass=0;pass<2;++pass){
            DecodeRun a[4];
            for(int i=0;i<arms;++i){int j=pass?arms-1-i:i;a[j]=generate(ctx,v,h,widths[j],(edit?j!=0:j==3)?&history:nullptr);}
            if(pass==0)anchor=a[0].ids;else need(anchor==a[0].ids,"greedy repeat");
            for(int j=0;j<arms;++j){
                const auto &r=a[j];us[j]+=r.us;total[j]+=r.ids.size();calls[j]+=r.calls;
                accept[j]+=r.accepted;offered[j]+=r.proposed;
                bool same=r.ids==anchor;passed[j]+=same;
                size_t pref=0;while(pref<std::min(r.ids.size(),anchor.size())&&r.ids[pref]==anchor[pref])++pref;
                f<<names[task]<<'\t'<<pass<<'\t'<<method[j]<<'\t'<<widths[j]<<'\t'<<r.ids.size()<<'\t'<<r.calls<<'\t'<<r.proposed<<'\t'<<r.accepted<<'\t'<<r.rolled<<'\t'<<r.us<<'\t'<<pref<<'\t'<<same<<'\n';
            }
        }
        if(edit){
            printf("EDIT   | %-6s | prior %lld us",names[task],(long long)build_us);
            for(int j=1;j<=2;++j){
                printf(" | w%d %d/2 replies %d/%d drafts %.2f/call ",widths[j],passed[j],accept[j],offered[j],double(total[j])/calls[j]);
                if(passed[j]==2)printf("%.3fx warm",double(us[0])/us[j]);else printf("REJECT");
            }
            puts("");continue;
        }
        printf("TINY   | %-6s | stock %d decisions",names[task],total[0]);
        for(int j=1;j<=2;++j){
            printf(" | w%d %d/%d replies %d/%d drafts %.2f decisions/call ",j==1?8:16,passed[j],2,accept[j],offered[j],double(total[j])/calls[j]);
            if(passed[j]==2)printf("%.3fx",double(us[0])/us[j]);else printf("REJECT");
        }
        if(task!=2){
            printf(" | neighbor %d/%d replies %d/%d drafts %.2f/call ",passed[3],2,accept[3],offered[3],double(total[3])/calls[3]);
            if(passed[3]==2)printf("%.3fx warm",double(us[0])/us[3]);else printf("REJECT");
            size_t same=0;
            for(size_t i=0;i<std::min(anchor.size(),previous.size());++i)same+=previous[i]==anchor[i];
            printf(" | prior %lld us same positions %zu/%zu",(long long)build_us,same,anchor.size());
        }
        puts("");
    }
    llama_free(ctx);llama_model_free(model);llama_backend_free();
}
