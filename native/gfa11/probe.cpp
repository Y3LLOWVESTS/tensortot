// Comparison adapter for the pinned CPU backend. All model FP work stays here.
#define main archived_gfa10_main
#include "bench.cpp"
#undef main
#include <immintrin.h>
#include <thread>
#include <dispatch/dispatch.h>
#include <libproc.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <limits>
#include <iomanip>
#include <iostream>
extern "C" uint64_t gfa10_stock8(int,float*,const void*,const gfa10_input*,int);
extern "C" uint64_t gfa10_packed8(int,float*,const void*,const gfa10_input*);
constexpr int N=26, W=6656, R=4096, RB=144*N, BYTES=R*RB;
using Bytes=std::vector<uint8_t>;
using Vec=std::vector<float>;
using Prep=std::array<gfa10_input,N>;

static void get(int fd, uint8_t *p, size_t n, uint64_t off) {
    while(n){ssize_t got=pread(fd,p,n,off);if(got<0&&errno==EINTR)continue;
        need(got>0,"short read");n-=got;p+=got;off+=got;}
}
static int64_t io_counter(){
    rusage_info_v2 ru{};
    if(proc_pid_rusage(getpid(),RUSAGE_INFO_V2,(rusage_info_t*)&ru))return -1;
    return int64_t(ru.ri_diskio_bytesread);
}
static int64_t now_us(){return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now().time_since_epoch()).count();}
static bool eq(float a,float b){return std::isfinite(a)&&std::isfinite(b)&&!memcmp(&a,&b,4);}
static Bytes pack(const Bytes &in){
    Bytes v(in.size()/144*133);
    for(size_t i=0;i<in.size()/144;++i){
        const auto *p=in.data()+144*i;auto *q=v.data()+133*i;
        memcpy(q,p,4);unsigned z=q[4]=p[8]&63;memcpy(q+5,p+16,128);
        uint8_t back[144];memcpy(back,q,4);memcpy(back+16,q+5,128);
        memset(back+4,1,4);memset(back+8,z|((z>>4)<<6),4);memset(back+12,1|((z&15)<<4),4);
        need(!memcmp(back,p,144),"nonuniform or bad inverse, keep GFA10");
    }
    return v;
}
static inline __m256i reduce8(__m256i *u){
    const auto lo=_mm256_hadd_epi32(_mm256_hadd_epi32(u[0],u[1]),_mm256_hadd_epi32(u[2],u[3]));
    const auto hi=_mm256_hadd_epi32(_mm256_hadd_epi32(u[4],u[5]),_mm256_hadd_epi32(u[6],u[7]));
    return _mm256_add_epi32(_mm256_permute2x128_si256(lo,hi,0x20),_mm256_permute2x128_si256(lo,hi,0x31));
}
// Direct prevalidated record. Use stock tile rounding, no expanded Q4_K temporary.
template<bool single> static void compact(const uint8_t *q, const gfa10_input *a, float *out){
    auto acc=_mm256_setzero_ps();
    __m256 lane[8]{};__m128 mins[8]{};
    const auto mask=_mm256_set1_epi8(15);
    for(int b=0;b<N;++b,q+=133,++a){
        __m256i u[8];
        for(int g=0;g<4;++g){
            auto t=_mm256_loadu_si256((const __m256i*)(q+5+32*g));
            auto lo=_mm256_and_si256(t,mask),hi=_mm256_and_si256(_mm256_srli_epi16(t,4),mask);
            #pragma clang loop unroll(full)
            for(int l=0;l<8;++l){
                const auto *x=a->q[l]+64*g;
                auto p=_mm256_maddubs_epi16(lo,_mm256_loadu_si256((const __m256i*)x));
                auto r=_mm256_maddubs_epi16(hi,_mm256_loadu_si256((const __m256i*)(x+32)));
                auto v=_mm256_add_epi16(p,r);
                u[l]=g?_mm256_add_epi16(u[l],v):v;
            }
        }
        for(auto &e:u)e=_mm256_madd_epi16(e,_mm256_set1_epi16(1));

        uint16_t d,m;memcpy(&d,q,2);memcpy(&m,q+2,2);
        if constexpr(single){
            const auto z=_mm_set1_epi16(q[4]);
            for(int l=0;l<8;++l){
                auto v=_mm_madd_epi16(z,_mm_loadu_si128((const __m128i*)a->group[l]));
                lane[l]=_mm256_fmadd_ps(_mm256_set1_ps(a->d[l]*_cvtsh_ss(d)),_mm256_cvtepi32_ps(u[l]),lane[l]);
                mins[l]=_mm_fmadd_ps(_mm_set1_ps(-a->d[l]*_cvtsh_ss(m)),_mm_cvtepi32_ps(v),mins[l]);
            }
            continue;
        }
        auto vv=_mm256_mullo_epi32(_mm256_set1_epi32(q[4]),_mm256_loadu_si256((const __m256i*)a->total));
        auto h=_mm256_mul_ps(_mm256_set1_ps(_cvtsh_ss(d)),_mm256_cvtepi32_ps(reduce8(u)));
        h=_mm256_fnmadd_ps(_mm256_set1_ps(_cvtsh_ss(m)),_mm256_cvtepi32_ps(vv),h);
        acc=_mm256_fmadd_ps(h,_mm256_loadu_ps(a->d),acc);
    }
    if constexpr(single){
        for(int l=0;l<8;++l){
            auto m=_mm_add_ps(mins[l],_mm_movehl_ps(mins[l],mins[l]));
            m=_mm_add_ss(m,_mm_movehdup_ps(m));
            auto t=_mm_add_ps(_mm256_extractf128_ps(lane[l],1),_mm256_castps256_ps128(lane[l]));
            t=_mm_add_ps(t,_mm_movehl_ps(t,t));
            t=_mm_add_ss(t,_mm_movehdup_ps(t));
            out[l]=_mm_cvtss_f32(t)+_mm_cvtss_f32(m);
        }
    }else _mm256_storeu_ps(out,acc);
}
enum Format {Fold,Compact,Pack8,CompactOne};
struct Tile {const uint8_t *w;const gfa10_input *a;float *out;int rows;Format kind;};
static void body(void *p,size_t ith){
    auto t=*(Tile*)p;
    for(int r=int(ith)*t.rows/4;r<int(ith+1)*t.rows/4;++r){
        auto o=t.out+8*r;
        if(t.kind==CompactOne) compact<true>(t.w+r*N*133,t.a,o);
        else if(t.kind==Compact) compact<false>(t.w+r*N*133,t.a,o);
        else if(t.kind==Pack8)gfa10_packed8(N,o,t.w+r*RB,t.a);
        else gfa10_stock8(N,o,t.w+r*RB,t.a,0);
    }
}
static void rows(const uint8_t *w,const Prep &a,float *o,int nr,Format kind=Fold){
    Tile t{w,a.data(),o,nr,kind};
    dispatch_apply_f(4,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&t,body);
}
static Prep prepare(const Vec &x,const Bytes &expect){
    Prep a{};Bytes q(8*N*292);
    for(int l=0;l<8;++l){
        quantize_row_q8_K(x.data()+l*W,q.data()+l*N*292,W);
        for(int b=0;b<N;++b){
            auto p=q.data()+(l*N+b)*292;
            memcpy(a[b].q[l],p+4,256);memcpy(&a[b].d[l],p,4);
            for(int i=0;i<256;++i){
                a[b].group[l][i/32]+=a[b].q[l][i];a[b].total[l]+=a[b].q[l][i];
            }
        }
    }
    need(q==expect,"saved q8k mismatch");
    return a;
}
static Vec stock(const Bytes &raw,const Vec &x,int width,int nr){
    Graph g(W,nr,4);
    memcpy(g.w->data,raw.data(),nr*RB);
    if(width==1){
        g.x=ggml_new_tensor_2d(g.ctx,GGML_TYPE_F32,W,1);
        g.y=ggml_mul_mat(g.ctx,g.w,g.x);g.g=ggml_new_graph_custom(g.ctx,16,false);
        ggml_build_forward_expand(g.g,g.y);
        g.plan=ggml_graph_plan(g.g,4,g.pool);g.work.resize(g.plan.work_size);g.plan.work_data=g.work.data();
    }
    Vec y(nr*8);
    for(int l=0;l<8;l+=width){
        memcpy(g.x->data,x.data()+l*W,width*W*4);
        g.compute(GFA10_STOCK,0);auto v=g.result();
        for(int i=0;i<width;++i)for(int r=0;r<nr;++r)y[r*8+l+i]=v[r+nr*i];
    }
    return y;
}
static int count_eq(const Vec &v,const Vec &w){
    need(v.size()>=w.size(),"compare length");int n=0;
    for(size_t i=0;i<w.size();i++)n+=eq(v[i],w[i]);return n;
}
static void stream(int fd,uint64_t off,int tile,bool overlap,const Prep &a,Vec &out,Bytes *buf,Format kind=Fold){
    const size_t bytes=tile*N*(kind==Compact?133:144);
    auto readone=[&](int i){get(fd,buf[i%2].data(),bytes,off+bytes*i);};
    int nt=R/tile;readone(0);
    for(int i=0;i<nt;++i){
        std::thread reader;
        if(overlap&&i+1<nt)reader=std::thread(readone,i+1);
        rows(buf[i%2].data(),a,out.data()+8*i*tile,tile,kind);
        if(reader.joinable())reader.join();
        if(!overlap&&i+1<nt)readone(i+1);
    }
}
#include "width.inc"
static void bench(const char *model,const char *cap,const char *log){
    ggml_cpu_init(); need(gfa10_integer_audit(),"GFA10 guard");
    auto range=projection_range(model);
    int fd=open(model,O_RDONLY);need(fd>=0&&fcntl(fd,F_NOCACHE,1)==0,"F_NOCACHE");
    std::ofstream file(log);need(bool(file),"timings file");
    file<<"pass\tarm\tus\tread_counter_B\n";
    constexpr int tile=512;
    Bytes buf[2]={Bytes(tile*RB),Bytes(tile*RB)};
    for(auto &b:buf)memset(b.data(),1,b.size());
    const char *names[]={"resident","direct133","packed8","direct133_one","serial","overlap","overlap_packed"};
    int64_t times[7][4]{};
    for(int part=0;part<2;part++){
        const int frame=part+2;
        const uint64_t off=range.off+(part?19968-R:0)*uint64_t(RB);
        Vec x(8*W),y(R*8);Bytes saved(8*N*292),raw(BYTES);
        std::ifstream f(std::string(cap)+"/activations.f32",std::ios::binary),q(std::string(cap)+"/activations.q8k",std::ios::binary);
        f.seekg(frame*x.size()*4);q.seekg(frame*saved.size());
        need(f.read((char*)x.data(),x.size()*4)&&q.read((char*)saved.data(),saved.size()),"fixture");
        auto a=prepare(x,saved);get(fd,raw.data(),BYTES,off);
        auto start=now_us();auto small=pack(raw);auto encode=now_us()-start;
        auto ref=stock(raw,x,8,R),one=stock(raw,x,1,R);
        rows(raw.data(),a,y.data(),R);exact(ref,y,"stock eight");
        rows(small.data(),a,y.data(),R,Compact);exact(ref,y,"compact");
        rows(raw.data(),a,y.data(),R,Pack8);auto packed=y;
        exact(one,packed,"FoldPacked vs Stock1");
        rows(small.data(),a,y.data(),R,CompactOne);exact(one,y,"compact vs Stock1");
        printf("WIDTH  | frame %d | vs 8 separate Stock1 projections | FoldStock %d/%d | FoldPacked %d/%d | direct133 both orders PASS | pack %lld us\n",frame,count_eq(ref,one),8*R,count_eq(packed,one),8*R,(long long)encode);
        for(int k=0;k<2;++k){
            const int p=part*2+k;
            for(int j=0;j<7;++j){
                const int arm=(k?6-j:j);
                const auto rb=io_counter();auto st=now_us();
                if(arm<4)rows(arm==1||arm==3?small.data():raw.data(),a,y.data(),R,Format(arm));
                else stream(fd,off,tile,arm!=4,a,y,buf,arm==6?Pack8:Fold);
                times[arm][p]=now_us()-st;auto re=io_counter();
                exact(arm==2||arm==3||arm==6?one:ref,y,names[arm]);
                file<<p<<'\t'<<names[arm]<<'\t'<<times[arm][p]<<'\t'<<(rb<0||re<rb?-1:re-rb)<<'\n';
            }
        }
    }
    width_probe(fd,range.off+uint64_t(RB)*8192,cap,buf,file);
    close(fd);
    for(int arm=1;arm<7;++arm){
        if(arm==2||arm==4||arm==6)continue;
        const int ctl=arm==5?4:arm==3?2:0;
        std::array<double,4> ratio{};int64_t total=0;
        for(int i=0;i<4;++i){total+=times[arm][i];ratio[i]=double(times[ctl][i])/times[arm][i];}
        std::sort(ratio.begin(),ratio.end());
        printf("SLICE  | %-15s mean %.3f ms | vs %s %.3fx paired median %.3fx min\n",names[arm],total/4000.,names[ctl],(ratio[1]+ratio[2])/2,ratio[0]);
    }
}
#include "delivery.inc"
#include "ffn.inc"
#include "draft.inc"
int main(int argc,char **argv){
    try{
        if(argc==5&&std::string(argv[1])=="ffn"){block_probe(argv[2],argv[3],argv[4]);return 0;}
        if(argc==5&&std::string(argv[1])=="fresh"){delivery(argv[2],argv[3],argv[4],false);return 0;}
        if(argc==5&&std::string(argv[1])=="wide"){delivery(argv[2],argv[3],argv[4],true);return 0;}
        if(argc==5&&std::string(argv[1])=="slice"){bench(argv[2],argv[3],argv[4]);return 0;}
        if(argc==4&&std::string(argv[1])=="draft"){draft(argv[2],argv[3]);return 0;}
        return 2;
    }catch(const std::exception &e){fprintf(stderr,"probe stopped | %s\n",e.what());return 1;}
}
