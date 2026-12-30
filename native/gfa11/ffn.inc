// The block starts after pre-FFN normalization and ends before post-FFN normalization.
constexpr int F=19968;
constexpr size_t MAT=74760192;
struct BlockGraph {
    ggml_context *c;
    ggml_tensor *w[3]{},*x=nullptr,*gate,*up,*act,*y;
    ggml_cgraph *g;
    ggml_threadpool *pool;
    ggml_cplan plan;
    Bytes work;
    BlockGraph(bool single){
        c=ggml_init({16*1024*1024,nullptr,false});need(c,"block arena");
        if(single){
            ggml_set_no_alloc(c,true);
            for(int i=0;i<3;i++)w[i]=ggml_new_tensor_2d(c,GGML_TYPE_Q4_K,i==2?F:W,i==2?W:F);
            ggml_set_no_alloc(c,false);
            x=ggml_new_tensor_2d(c,GGML_TYPE_F32,W,1);
            gate=ggml_mul_mat(c,w[0],x);up=ggml_mul_mat(c,w[1],x);
        }else{
            gate=ggml_new_tensor_2d(c,GGML_TYPE_F32,F,16);
            up=ggml_new_tensor_2d(c,GGML_TYPE_F32,F,16);
        }
        act=ggml_swiglu_split(c,gate,up);
        y=single?ggml_mul_mat(c,w[2],act):act;
        g=ggml_new_graph_custom(c,32,false);ggml_build_forward_expand(g,y);
        auto tp=ggml_threadpool_params_default(4);pool=ggml_threadpool_new(&tp);need(pool,"pool");
        plan=ggml_graph_plan(g,4,pool);work.resize(plan.work_size);
        plan.work_data=work.data();
    }
    void compute(){need(ggml_graph_compute(g,&plan)==GGML_STATUS_SUCCESS,"FFN graph");}
    ~BlockGraph(){ggml_threadpool_free(pool);ggml_free(c);}
};
struct Batch16 {
    gfa10_input a[2][78];
    void load(const float *x,int width){
        int nb=width/256;
        alignas(64) uint8_t tmp[78*292];
        for(int l=0;l<16;++l){
            memset(tmp,0,nb*292);quantize_row_q8_K(x+l*width,tmp,width);
            for(int b=0;b<nb;++b){
                auto &z=a[l/8][b];int j=l%8;auto *p=tmp+292*b;
                memcpy(z.q[j],p+4,256);memcpy(&z.d[j],p,4);z.total[j]=0;
                int16_t s[16];memcpy(s,p+260,32);
                for(int h=0;h<8;++h){z.group[j][h]=s[h*2]+s[h*2+1];z.total[j]+=z.group[j][h];}
            }
        }
    }
};
struct Work16 {const uint8_t *w;const Batch16 *in;float *dst;int count,nb,height;};
static void halfrows(void *p,size_t tid){
    auto t=*(Work16*)p;
    for(int r=int(tid)*t.count/4;r<int(tid+1)*t.count/4;++r){
        for(int j=0;j<2;++j){
            float v[8];gfa10_packed8(t.nb,v,t.w+144*t.nb*r,t.in->a[j]);
            for(int l=0;l<8;++l)t.dst[(8*j+l)*t.height+r]=v[l];
        }
    }
}
static void matrix16(int fd,uint64_t off,int width,int height,const Batch16 &a,float *dst,Bytes *buf){
    int nb=width/256,tile=width==W?1536:512;
    const size_t sz=nb*144*tile;
    need(height==tile*13&&sz==buf[0].size(),"FFN tiling");
    auto read=[&](int i){get(fd,buf[i%2].data(),sz,off+i*sz);};
    read(0);
    for(int i=0;i<13;++i){
        std::thread th;if(i<12)th=std::thread(read,i+1);
        Work16 t{buf[i%2].data(),&a,dst+i*tile,tile,nb,height};
        dispatch_apply_f(4,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&t,halfrows);
        if(th.joinable())th.join();
    }
}
static void block_probe(const char *model,const char *cap,const char *log){
    ggml_cpu_init();gfa10_set(GFA10_STOCK,0);
    projection_range(model);
    auto *g=gguf_init_from_file(model,{true,nullptr});need(g,"FFN directory");
    const int mapfd=open(model,O_RDONLY),io=open(model,O_RDONLY);
    need(mapfd>=0&&io>=0&&fcntl(io,F_NOCACHE,1)==0,"FFN read");
    BlockGraph single(true),silu(false);
    Bytes buf[2]={Bytes(MAT/13),Bytes(MAT/13)};
    for(auto &v:buf)memset(v.data(),1,v.size());
    std::vector<Batch16> bank(1);
    Vec x(16*W),out(16*W);
    std::ifstream f(std::string(cap)+"/activations.f32",std::ios::binary);
    f.seekg(x.size()*4);need(bool(f.read((char*)x.data(),x.size()*4)),"frames 2 and 3");
    std::ofstream t(log);need(bool(t),"ffn output");
    t<<"layer\tpre_stream_pages\tpre_map_pages\tpages\tstream_us\tmap_us\tstream_read_B\tmap_read_B\toutputs\n";
    const bool cold=getenv("GFA11_COLD")!=nullptr;
    for(int original:{2,31,0}){
        int layer=original+int(cold);
        uint64_t off[3];const char *names[]={"gate","up","down"};
        for(int j=0;j<3;++j){
            auto name="blk."+std::to_string(layer)+".ffn_"+names[j]+".weight";
            auto id=gguf_find_tensor(g,name.c_str());
            need(id>=0&&gguf_get_tensor_type(g,id)==GGML_TYPE_Q4_K&&gguf_get_tensor_size(g,id)==MAT,"FFN type");
            auto ne=gguf_get_tensor_ne(g,id);need(ne[0]==(j==2?F:W)&&ne[1]==(j==2?W:F),"FFN shape");
            off[j]=gguf_get_data_offset(g)+gguf_get_tensor_offset(g,id);
            need(off[j]==off[0]+j*MAT&&off[j]+MAT<=15686273440ULL,"FFN bounds");
        }
        size_t page=getpagesize(),skip=off[0]%page,len=((3*MAT+skip+page-1)/page)*page;
        auto *p=(uint8_t*)mmap(nullptr,len,PROT_READ,MAP_PRIVATE,mapfd,off[0]-skip);
        need(p!=MAP_FAILED,"FFN map");
        auto cached=[&](){
            std::vector<char> state(len/page);
            if(mincore((char*)p,len,state.data()))return -1;
            int count=0;for(char e:state)count+=e&MINCORE_INCORE;return count;
        };
        for(int i=0;i<3;++i)single.w[i]->data=p+skip+i*MAT;
        if(cold){
            memcpy(single.x->data,x.data(),W*4);
            int c=cached();auto startio=io_counter(),tick=now_us();single.compute();
            auto time=now_us()-tick,endio=io_counter();int64_t delta=startio<0||endio<startio?-1:endio-startio;
            for(int j=0;j<W;++j)need(std::isfinite(((float*)single.y->data)[j]),"cold stock nonfinite");
            t<<layer<<"\t-1\t"<<c<<"\t"<<len/page<<"\t-1\t"<<time<<"\t-1\t"<<delta<<"\t"<<W<<"\n";
            printf("MAP %2d | stock1 %.1f ms | pre-resident %d of %zu | read %lld B | %s\n",layer,time/1000.,c,len/page,(long long)delta,c==0&&delta>=int64_t(3*MAT)*95/100?"cold":"descriptive only");
            munmap(p,len);continue;
        }
        int c0=cached();auto i0=io_counter(),start=now_us();
        auto &b=bank[0];b.load(x.data(),W);
        matrix16(io,off[0],W,F,b,(float*)silu.gate->data,buf);
        matrix16(io,off[1],W,F,b,(float*)silu.up->data,buf);
        silu.compute();b.load((float*)silu.act->data,F);
        matrix16(io,off[2],F,W,b,out.data(),buf);
        auto ts=now_us()-start,i1=io_counter();
        int c1=cached();int64_t tm=0,delta=-1;
        for(int l=0;l<16;++l){
            memcpy(single.x->data,x.data()+l*W,W*4);
            auto i2=io_counter(),s=now_us();single.compute();
            if(!l){tm=now_us()-s;auto i3=io_counter();if(i2>=0&&i3>=i2)delta=i3-i2;}
            for(auto pair:{std::make_pair(single.gate,silu.gate),std::make_pair(single.up,silu.up),std::make_pair(single.act,silu.act)}){
                need(!memcmp(pair.first->data,(float*)pair.second->data+l*F,F*4),"intermediate mismatch");
            }
            for(int j=0;j<W;++j)need(eq(((float*)single.y->data)[j],out[l*W+j]),"FFN output mismatch");
        }
        t<<layer<<'\t'<<c0<<'\t'<<c1<<'\t'<<len/page<<'\t'<<ts<<'\t'<<tm<<'\t'<<(i0<0||i1<i0?-1:i1-i0)<<'\t'<<delta<<'\t'<<out.size()<<'\n';
        printf("FFN %2d | stock1 %.1f ms | stream16 %.1f ms | pre-resident %d/%d of %zu | 106496 outputs exact | ",layer,tm/1000.,ts/1000.,c0,c1,len/page);
        if(c0==0&&c1==0&&i1-i0>=int64_t(3*MAT)*95/100&&delta>=int64_t(3*MAT)*95/100)
            printf("full use %.2fx | need %.2f for 14x and %.2f for 20x\n",16.*tm/ts,14.*ts/tm,20.*ts/tm);
        else puts("timing descriptive only");
        munmap(p,len);
    }
    close(io);close(mapfd);gguf_free(g);
}
