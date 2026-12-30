// Break-even on real inputs. Each arm makes one ordered read of the same middle slice.
// The width sweep is a projection cost, never a simulated count of accepted tokens.
extern "C" void ggml_vec_dot_q4_K_q8_K(int,float*,size_t,const void*,size_t,const void*,size_t,int);
struct Window {
    const uint8_t *raw,*first;
    const Prep *prep;
    float *dst;
    int width;
};
static void window_row(void *p,size_t tid){
    auto &w=*(Window*)p;
    for(int r=int(tid)*128;r<int(tid+1)*128;++r){
        auto row=w.raw+r*RB;
        if(w.width==1) ggml_vec_dot_q4_K_q8_K(W,w.dst+r,0,row,0,w.first,0,1);
        else for(int j=0;j<w.width/8;++j)
            gfa10_packed8(N,w.dst+j*R*8+r*8,row,w.prep[j].data());
    }
}
static void width_probe(int fd,uint64_t off,const char *cap,Bytes *buf,std::ofstream &file){
    constexpr int nr=512;
    std::array<Prep,4> prep{};
    Vec oracle(32*R),first(R);
    Bytes raw(BYTES),q(8*N*292);
    get(fd,raw.data(),BYTES,off);
    for(int i=0;i<4;++i){
        const int frame=(i+2)%4;
        Vec x(8*W);Bytes f8(8*N*292);
        std::ifstream f(std::string(cap)+"/activations.f32",std::ios::binary),s(std::string(cap)+"/activations.q8k",std::ios::binary);
        f.seekg(frame*x.size()*4);s.seekg(frame*f8.size());
        need(f.read((char*)x.data(),x.size()*4)&&s.read((char*)f8.data(),f8.size()),"width inputs");
        prep[i]=prepare(x,f8);if(i==0)q=f8;
        auto a=stock(raw,x,1,R);
        std::copy(a.begin(),a.end(),oracle.begin()+i*8*R);
    }
    for(int i=0;i<R;++i)first[i]=oracle[i*8];
    const int width[]={1,8,16,32};
    int64_t us[4][4]{};
    Vec y(32*R);
    constexpr int order[][4]={{0,1,3,2},{2,3,1,0},{1,2,0,3},{3,0,2,1}};
    for(int pass=0;pass<4;++pass)for(int j:order[pass]){
        const int n=width[j];
        auto i0=io_counter();auto t=now_us();
        auto read=[&](int i){get(fd,buf[i%2].data(),nr*RB,off+i*nr*RB);};
        read(0);
        for(int i=0;i<R/nr;++i){
            std::thread next;
            if(i+1<R/nr)next=std::thread(read,i+1);
            Window w{buf[i%2].data(),q.data(),prep.data(),y.data()+i*nr*(n==1?1:8),n};
            dispatch_apply_f(4,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&w,window_row);
            if(next.joinable())next.join();
        }
        us[pass][j]=now_us()-t;auto i1=io_counter();
        file<<pass<<"\twidth"<<n<<'\t'<<us[pass][j]<<'\t'<<(i0<0||i1<i0?-1:i1-i0)<<'\n';
        if(n==1)exact(first,Vec(y.begin(),y.begin()+R),"Stock1 stream");
        else exact(Vec(oracle.begin(),oracle.begin()+R*n),Vec(y.begin(),y.begin()+R*n),"width vs Stock1");
    }
    for(int j=0;j<4;++j){
        std::array<double,4> a{};
        int64_t sum=0;
        for(int i=0;i<4;++i){a[i]=double(us[i][j])/us[i][0];sum+=us[i][j];}
        std::sort(a.begin(),a.end());double cost=(a[1]+a[2])/2;
        printf("WINDOW | %2d inputs | %.3f ms | %.2fx cost | need %.2f useful for 20x vs streamed one | Stock1 bits PASS\n",width[j],sum/4000.,cost,20*cost);
    }
}
