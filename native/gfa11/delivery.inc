// Fresh, disjoint windows. Rotate all three arms through each slot before reading
// back that layer for reference. The layer-zero inputs are workload probes only.
struct Mapping {
    uint8_t *p;size_t size,skip;
    Mapping(int fd,uint64_t off){
        auto page=size_t(getpagesize());skip=off%page;
        size=(skip+BYTES+page-1)/page*page;
        p=(uint8_t*)mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,off-skip);
        need(p!=MAP_FAILED,"map window");
    }
    ~Mapping(){munmap(p,size);}
    int cached() const {
        std::vector<char> state(size/getpagesize());
        if(mincore((char*)p,size,state.data()))return -1;
        int cnt=0;for(auto e:state)cnt+=e&MINCORE_INCORE;return cnt;
    }
};
static void delivery(const char *model,const char *cap,const char *log,bool wide){
    ggml_cpu_init();
    const auto range=projection_range(model);
    auto *g=gguf_init_from_file(model,{true,nullptr});need(g,"directory");
    int fd=open(model,O_RDONLY),uncached=open(model,O_RDONLY);
    need(fd>=0&&uncached>=0&&fcntl(uncached,F_NOCACHE,1)==0,"read-only handles");
    Vec x[3];Bytes q(8*N*292);
    Prep a[3];
    for(int i=0;i<(wide?3:1);++i){
        x[i].resize(8*W);Bytes codes(q.size());
        std::ifstream f(std::string(cap)+"/activations.f32",std::ios::binary),s(std::string(cap)+"/activations.q8k",std::ios::binary);
        f.seekg((3-i)*x[i].size()*4);s.seekg((3-i)*codes.size());
        need(f.read((char*)x[i].data(),x[i].size()*4)&&s.read((char*)codes.data(),codes.size()),"frame");
        a[i]=prepare(x[i],codes);if(!i)q=codes;
    }
    std::ofstream file(log);need(bool(file),"output");
    file<<"layer\tslot\tarm\toffset\tus\tpages_in_core\tpages\tread_counter_B\tmajflt\tminflt\tscores\n";
    const int normal[]={5,17,33,45,11,39}, other[]={7,19,35,47,13,41};
    const int *layers=wide?other:normal;
    const int orders[][3]={{0,1,2},{1,2,0},{2,0,1},{2,1,0},{0,2,1},{1,0,2}};
    const char *names[]={"map1",wide?"read16":"read1",wide?"read24":"read8"};
    const int widths[]={1,wide?16:1,wide?24:8};
    int64_t tt[6][3]{};
    constexpr int tile=512;
    Bytes buf[2]={Bytes(tile*RB),Bytes(tile*RB)};
    for(auto &b:buf)memset(b.data(),1,b.size());
    std::array<Vec,3> out;
    for(auto &o:out){o.resize((wide?24:8)*R);std::fill(o.begin(),o.end(),1);}
    Bytes fixture(BYTES);
    get(fd,fixture.data(),BYTES,range.off);
    Window warm{fixture.data(),q.data(),a,out[0].data(),1};
    dispatch_apply_f(4,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&warm,window_row);
    warm.width=8;dispatch_apply_f(4,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&warm,window_row);
    int cold=0,seen=0;
    for(int k=0;k<6;++k){
        auto name="blk."+std::to_string(layers[k])+".ffn_up.weight";
        int id=gguf_find_tensor(g,name.c_str());
        need(id>=0&&gguf_get_tensor_type(g,id)==GGML_TYPE_Q4_K&&gguf_get_tensor_size(g,id)==range.bytes,"tensor");
        auto ne=gguf_get_tensor_ne(g,id);need(ne[0]==W&&ne[1]==19968,"shape");
        uint64_t base=gguf_get_data_offset(g)+gguf_get_tensor_offset(g,id);
        uint64_t offsets[3];
        for(int slot=0;slot<3;++slot){
            const int arm=orders[k][slot],n=widths[arm];
            const uint64_t off=base+uint64_t(slot*7424)*RB;offsets[arm]=off;
            need(off+BYTES<=base+range.bytes,"window");
            Mapping map(fd,off);
            int cached=map.cached();int pages=int(map.size/getpagesize());
            cold+=cached==0;seen+=cached>=0;
            auto &y=out[arm];
            rusage r0{},r1{};getrusage(RUSAGE_SELF,&r0);
            const auto count0=io_counter(),t0=now_us();
            auto read=[&](int i){get(uncached,buf[i%2].data(),tile*RB,off+i*tile*RB);};
            if(arm)read(0);
            for(int i=0;i<R/tile;++i){
                std::thread next;
                if(arm&&i+1<R/tile)next=std::thread(read,i+1);
                Window w{arm?buf[i%2].data():map.p+map.skip+i*tile*RB,q.data(),a,y.data()+i*tile*(n==1?1:8),n};
                dispatch_apply_f(4,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&w,window_row);
                if(next.joinable())next.join();
            }
            tt[k][arm]=now_us()-t0;auto count1=io_counter();getrusage(RUSAGE_SELF,&r1);
            file<<layers[k]<<'\t'<<slot<<'\t'<<names[arm]<<'\t'<<off<<'\t'<<tt[k][arm]<<'\t'<<cached<<'\t'<<pages<<'\t'<<(count0<0||count1<count0?-1:count1-count0)<<'\t'<<r1.ru_majflt-r0.ru_majflt<<'\t'<<r1.ru_minflt-r0.ru_minflt<<'\t'<<R*n<<'\n';
        }
        for(int arm=0;arm<3;++arm){
            get(fd,fixture.data(),BYTES,offsets[arm]);
            for(int j=0;j<std::max(1,widths[arm]/8);++j){
                auto ref=stock(fixture,x[j],1,R);
                if(widths[arm]>1)exact(ref,Vec(out[arm].begin()+j*8*R,out[arm].begin()+(j+1)*8*R),"fresh vs Stock1");
                else for(int i=0;i<R;++i)need(eq(ref[i*8],out[arm][i]),"first touch Stock1");
            }
        }
    }
    gguf_free(g);close(uncached);close(fd);
    auto median6=[](std::array<double,6> v){std::sort(v.begin(),v.end());return (v[2]+v[3])/2;};
    std::array<double,6> one{},eight{};
    for(int i=0;i<6;++i){one[i]=double(tt[i][0])/tt[i][1];eight[i]=double(tt[i][0])/tt[i][2];}
    double ratio=median6(eight);
    if(wide){
        for(int j=1;j<=2;++j){
            double z=median6(j==1?one:eight);
            printf("WIDE   | %d/%d zero resident | map1/%s %.3fx | full use %.2fx | 20x needs %.2f/%d | Stock1 PASS\n",cold,seen,names[j],z,z*widths[j],20/z,widths[j]);
        }
    }else printf("FRESH  | %d/%d zero resident at check (18 windows) | map1/read1 %.3fx | map1/read8 %.3fx | 8 useful %.2fx | 20x needs %.2f/8 | 245760 Stock1 scores PASS\n",cold,seen,median6(one),ratio,ratio*8,20/ratio);
}
