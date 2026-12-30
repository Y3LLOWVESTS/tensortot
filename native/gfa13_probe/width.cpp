#include "gguf.h"
#include "ggml-cpu.h"
#include "../gfa10/layout.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

// Standalone CPU comparison adapter. No model execution or token timing.
extern "C" {
uint64_t gfa10_packed8(int,float *,const void *,const gfa10_input *);
void quantize_row_q8_K(const float *,void *,int64_t);
void ggml_vec_dot_q4_K_q8_K(int,float *,size_t,const void *,size_t,const void *,size_t,int);
void ggml_vec_dot_q6_K_q8_K(int,float *,size_t,const void *,size_t,const void *,size_t,int);
}
struct Q8 { float d; int8_t qs[256]; int16_t bsums[16]; };
static_assert(sizeof(Q8)==292);
constexpr int maxw=256;
using Clock=std::chrono::steady_clock;

static bool sample(gguf_context *g,FILE *file,const char *name,bool panels) {
    auto id=gguf_find_tensor(g,name);
    if(id<0)return false;
    auto ne=gguf_get_tensor_ne(g,id);
    auto type=gguf_get_tensor_type(g,id);
    bool four=type==GGML_TYPE_Q4_K;
    if((!four&&type!=GGML_TYPE_Q6_K)||ne[0]%256||ne[0]<256||ne[0]>25600)return false;
    int k=int(ne[0]), nb=k/256, rb=nb*(four?144:210);
    int rows=(2*1024*1024/rb)/4*4;
    if(rows>ne[1]||!rows)return false;
    std::vector<unsigned char> w(rows*rb);
    auto off=gguf_get_data_offset(g)+gguf_get_tensor_offset(g,id);
    if(fseeko(file,off,SEEK_SET)||fread(w.data(),1,w.size(),file)!=w.size())return false;
    std::vector<Q8> q(maxw*nb);
    std::vector<gfa10_input> a(maxw/8*nb);
    std::vector<float> out(maxw*rows);
    uint32_t seed=13;
    for(int l=0;l<maxw;l++)for(int b=0;b<nb;b++){
        float x[256];
        for(float &v:x){seed=1664525u*seed+1013904223u;v=float(int(seed>>16)-32768)/32768;}
        auto &p=q[l*nb+b];
        quantize_row_q8_K(x,&p,256);
        if(!four)continue;
        auto &z=a[l/8*nb+b];int j=l%8;
        memcpy(z.q[j],p.qs,256);z.d[j]=p.d;
        for(int h=0;h<8;h++){
            z.group[j][h]=p.bsums[2*h]+p.bsums[2*h+1];
            z.total[j]+=z.group[j][h];
        }
    }
    uint64_t unit=0;
    if(four)for(int i=0;i<rows;i++){
        float s[8],ref;
        auto row=w.data()+i*rb;
        unit+=gfa10_packed8(nb,s,row,a.data());
        for(int j=0;j<8;j++){
            ggml_vec_dot_q4_K_q8_K(k,&ref,0,row,0,q.data()+j*nb,0,1);
            if(memcmp(&ref,s+j,sizeof ref)!=0)return false;
        }
    }
    auto worker=[&](int me,int width,int panel){
        for(int base=0;base<width;base+=panel)
        for(int i=me*rows/4;i<(me+1)*rows/4;i++){
            auto row=w.data()+i*rb;
            int end=std::min(width,base+panel);
            if(four)for(int l=base;l<end;l+=8){
                float s[8];
                gfa10_packed8(nb,s,row,a.data()+l/8*nb);
                for(int j=0;j<8;j++)out[(l+j)*rows+i]=s[j];
            }else for(int l=base;l<end;l++)
                ggml_vec_dot_q6_K_q8_K(k,&out[l*rows+i],0,row,0,q.data()+l*nb,0,1);
        }
    };
    auto run=[&](int width,int panel){
        auto start=Clock::now();
        std::thread t1(worker,1,width,panel),t2(worker,2,width,panel),t3(worker,3,width,panel);
        worker(0,width,panel);
        t1.join();t2.join();t3.join();
        return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count();
    };
    run(24,24);
    if(panels){
        for(int width:{24,64,128,256}){
            std::vector<float> ref;
            for(int panel:{width,16,16,width}){
                auto us=run(width,panel);
                if(ref.empty())ref.assign(out.begin(),out.begin()+rows*width);
                else if(memcmp(ref.data(),out.data(),ref.size()*sizeof(float)))return false;
                printf("%s\t%d\t%d\t%d\t%lld\n",name,rows,width,panel,(long long)us);
            }
        }
        return true;
    }
    for(int width:{24,48,64,128,256,256,128,64,48,24}){
        auto us=run(width,width);
        printf("%s\t%s\t%d\t%d\t%llu\t%d\t%d\t%lld\n",name,four?"Q4_K":"Q6_K",k,rows,
               (unsigned long long)unit,four?nb*rows:0,width,(long long)us);
    }
    return true;
}
int main(int argc,char **argv){
    bool panels=argc==3 && !strcmp(argv[2],"panels");
    if(argc!=2&&!panels)return 2;
    ggml_cpu_init();
    auto g=gguf_init_from_file(argv[1],{true,nullptr});
    FILE *f=fopen(argv[1],"rb");
    if(!g||!f)return 1;
    puts(panels?"tensor\trows\twidth\tpanel\tus":"tensor\ttype\tk\trows\tunit\tq4_blocks\twidth\tus");
    for(auto name:{"blk.0.ffn_gate.weight","blk.0.ffn_down.weight","blk.8.ffn_down.weight",
                   "blk.0.attn_output.weight","output.weight","blk.63.ffn_up.weight"})
        if(!sample(g,f,name,panels)){fprintf(stderr,"Sample or lane check failed for %s\n",name);return 1;}
    fclose(f);
    gguf_free(g);
}
