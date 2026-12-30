#!/bin/bash
set -euo pipefail
umask 077
export LC_ALL=C
root="${TT_ROOT:-$HOME/Desktop/tensortot}"
cd "$root"
root="$PWD"
part="${1:-pilot}"
[[ "$part" == pilot || "$part" == confirm ]] || { echo "Use pilot or confirm" >&2; exit 2; }
b="$root/build/gfa08/ollama-f15458bf676886a48e2d8792f8cf6735fae19794"
a="${GFA_CAPTURE:-$root/runs/gfa08/capture.vnUtXQ}"
m="${GFA_MODEL:-$HOME/Downloads/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
[[ "$(uname -s)" == Darwin && "$(uname -m)" == x86_64 && -f "$b/bin/libllama.dylib" && -f "$a/activations.f32" && -f "$a/activations.q8k" && -f "$m" && "$(stat -f %z "$m")" == 15686273440 ]] || { echo "Requires the local Intel Mac GFA08 build, Glimmer file and four-step capture" >&2; exit 1; }
[[ "$(grep -c '^if .*mode.*== check ' scripts/gfa09.sh)" == 1 && -f native/gfa09/hook.inc && -f native/gfa09/shared8.inc ]] || exit 1
t="$(mktemp -d "${TMPDIR:-/tmp}/tt-gfa10.XXXXXX")"
trap 'rm -rf "$t"' EXIT
mkdir -p "$t/native/gfa09" "$t/scripts"
n="$t/native/gfa09"
awk '/^if .*mode.*== check /{exit} {print}' scripts/gfa09.sh > "$t/scripts/build.sh"
cp native/gfa09/shared8.inc "$n/shared8.inc"
awk '
/^void gfa09_dot8/ {print "void pilot8(int n,float *out,const void *vx,const void *vy,size_t stride,int mode,const int32_t *total);"}
/^    for .*r = start/ {
print "    int32_t total[26*8];"
print "    if (gfa09_mode>=3) { GGML_ASSERT(w->ne[0]==6656); for(int j=0;j<26;j++) for(int l=0;l<8;l++){ int32_t u=0; for(int h=0;h<16;h++){int16_t v; memcpy(&v,q+l*stride+j*292+260+2*h,2); u+=v;} total[8*j+l]=u; } }"
}
/^        if \(gfa09_mode == 1\) \{/ {
print "        if (gfa09_mode>=3) pilot8((int)w->ne[0],scores,row,q,stride,gfa09_mode,total); else"
}
/if \(gfa09_mode == 1 && r == start\)/ {sub(/gfa09_mode == 1/, "gfa09_mode == -1")}
{print}
' native/gfa09/hook.inc > "$n/hook.inc"
grep -q 'if (gfa09_mode>=3) pilot8' "$n/hook.inc"
grep -q 'gfa09_mode == -1' "$n/hook.inc"
cat >> "$n/shared8.inc" <<'C'
void pilot8(int n,float *out,const void *vx,const void *vy,size_t stride,int mode,const int32_t *total);
void pilot8(int n,float *out,const void *vx,const void *vy,size_t stride,int mode,const int32_t *total) {
    const block_q4_K *w=vx;
    const char *y=vy;
    __m256 accum[8], tiled=_mm256_setzero_ps();
    __m128 sub[8];
    const __m256i mask=_mm256_set1_epi8(15);
    for(int l=0;l<8;l++){accum[l]=_mm256_setzero_ps();sub[l]=_mm_setzero_ps();}
    for(int i=0;i<n/256;i++){
        uint32_t h[3];
        memcpy(h,w[i].scales,12);
        int z=h[1]&63;
        GGML_ASSERT(h[0]==0x01010101u && h[1]==((unsigned)z|((unsigned)(z>>4)<<6))*0x01010101u && h[2]==(1u+((unsigned)(z&15)<<4))*0x01010101u);
        __m256i sum[8];
        for(int j=0;j<4;j++){
            __m256i bits=_mm256_loadu_si256((const __m256i *)(w[i].qs+32*j));
            __m256i lo=_mm256_and_si256(bits,mask), hi=_mm256_and_si256(_mm256_srli_epi16(bits,4),mask);
            #pragma clang loop unroll(full)
            for(int l=0;l<8;l++){
                const block_q8_K *a=(const block_q8_K *)(y+l*stride)+i;
                __m256i p=_mm256_maddubs_epi16(lo,_mm256_loadu_si256((const __m256i *)(a->qs+64*j)));
                __m256i q=_mm256_maddubs_epi16(hi,_mm256_loadu_si256((const __m256i *)(a->qs+64*j+32)));
                __m256i v=_mm256_add_epi16(p,q);
                sum[l]=j==0?v:_mm256_add_epi16(sum[l],v);
            }
        }
        float d=GGML_CPU_FP16_TO_FP32(w[i].d), m=GGML_CPU_FP16_TO_FP32(w[i].dmin);
        float ad[8];
        for(int l=0;l<8;l++){
            const block_q8_K *a=(const block_q8_K *)(y+l*stride)+i;
            ad[l]=a->d;
            sum[l]=_mm256_madd_epi16(sum[l],_mm256_set1_epi16(1));
            if(mode==3){
                __m256i v=_mm256_loadu_si256((const __m256i *)a->bsums);
                __m128i g=_mm_hadd_epi16(_mm256_castsi256_si128(v),_mm256_extracti128_si256(v,1));
                __m128i h4=_mm_madd_epi16(_mm_set1_epi16((short)z),g);
                sub[l]=_mm_fmadd_ps(_mm_set1_ps(-ad[l]*m),_mm_cvtepi32_ps(h4),sub[l]);
                accum[l]=_mm256_fmadd_ps(_mm256_set1_ps(ad[l]*d),_mm256_cvtepi32_ps(sum[l]),accum[l]);
            }
        }
        if(mode==4){
            __m256i lo=_mm256_hadd_epi32(_mm256_hadd_epi32(sum[0],sum[1]),_mm256_hadd_epi32(sum[2],sum[3]));
            __m256i hi=_mm256_hadd_epi32(_mm256_hadd_epi32(sum[4],sum[5]),_mm256_hadd_epi32(sum[6],sum[7]));
            __m256i u=_mm256_add_epi32(_mm256_permute2x128_si256(lo,hi,0x20),_mm256_permute2x128_si256(lo,hi,0x31));
            __m256i v=_mm256_mullo_epi32(_mm256_set1_epi32(z),_mm256_loadu_si256((const __m256i *)(total+8*i)));
            __m256 f=_mm256_mul_ps(_mm256_set1_ps(d),_mm256_cvtepi32_ps(u));
            f=_mm256_fnmadd_ps(_mm256_set1_ps(m),_mm256_cvtepi32_ps(v),f);
            tiled=_mm256_fmadd_ps(f,_mm256_loadu_ps(ad),tiled);
        }
    }
    if(mode==4){_mm256_storeu_ps(out,tiled);return;}
    for(int l=0;l<8;l++){
        __m128 v=_mm_add_ps(sub[l],_mm_movehl_ps(sub[l],sub[l]));
        v=_mm_add_ss(v,_mm_movehdup_ps(v));
        out[l]=hsum_float_8(accum[l])+_mm_cvtss_f32(v);
    }
}
C
cat > "$n/bench.cpp" <<'CPP'
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
#include <string>
extern "C" void gfa09_set_mode(int);
extern "C" uint64_t gfa09_hits();
extern "C" void quantize_row_q8_K(const float *,void *,int64_t);
static void check(bool ok,const char *why){if(!ok){fprintf(stderr,"STOP %s\n",why);exit(1);}}
int main(int argc,char **argv){
    check(argc==4,"arguments");
    const bool confirm=std::string(argv[3])=="confirm";
    constexpr int k=6656, lanes=8;
    const int rows=confirm?2048:256, steps=confirm?2:4, count=rows*lanes, reps=4, threads=confirm?4:1;
    ggml_cpu_init();
    auto *ctx=ggml_init({16*1024*1024,nullptr,false});
    auto *w=ggml_new_tensor_2d(ctx,GGML_TYPE_Q4_K,k,rows);
    auto *x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,lanes);
    check(ggml_nbytes(w)==size_t(3744*rows) && ggml_row_size(GGML_TYPE_Q8_K,k)==7592,"unexpected layout");
    std::ifstream model(argv[1],std::ios::binary);
    char *dest=(char*)w->data;
    for(long long base:{1574009248LL,1648769440LL})for(int i=0;i<(confirm?1:16);i++){
        model.seekg(base+(confirm?8:1248LL*i)*3744);
        int len=(confirm?1024:8)*3744;
        check(bool(model.read(dest,len)),"weight sample"); dest+=len;
    }
    int valid=0;
    for(int i=0;i<rows*26;i++){
        auto *h=(unsigned char*)w->data+144*i+4; bool ok=true;
        for(int j=0;j<4;j++)ok=ok&&((h[j]&63)==1)&&(((h[j+8]&15)|((h[j]>>6)<<4))==1)&&((h[j+4]&63)==(h[4]&63))&&(((h[j+8]>>4)|((h[j+4]>>6)<<4))==(h[4]&63));
        valid+=ok;
    }
    check(valid==rows*26,"sample contains unsupported headers");
    std::ifstream f(std::string(argv[2])+"/activations.f32",std::ios::binary);
    std::ifstream q(std::string(argv[2])+"/activations.q8k",std::ios::binary);
    std::vector<float> frames(steps*lanes*k);
    std::vector<unsigned char> saved(7592*lanes*steps),test(saved.size());
    if(confirm){ f.seekg(2*lanes*k*4);q.seekg(2*lanes*7592); }
    check(bool(f.read((char*)frames.data(),frames.size()*4))&&bool(q.read((char*)saved.data(),saved.size())),"capture");
    for(int i=0;i<steps*lanes;i++) quantize_row_q8_K(frames.data()+i*k,test.data()+7592*i,k);
    check(test==saved,"capture quantizer mismatch");
    auto *y=ggml_mul_mat(ctx,w,x);
    auto *g=ggml_new_graph_custom(ctx,16,false);ggml_build_forward_expand(g,y);
    auto tp=ggml_threadpool_params_default(threads);
    auto *pool=confirm?ggml_threadpool_new(&tp):nullptr;
    check(!confirm||pool,"threadpool");
    auto plan=ggml_graph_plan(g,threads,pool);
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data=work.data();
    const char *names[]={"Stock8","Shared8","Packed8","FoldPacked","FoldStock"};
    std::vector<float> out[5]; for(auto &o:out)o.resize(count*steps);
    auto run=[&](int mode,int repeat){
        gfa09_set_mode(mode); double us=0;
        for(int t=0;t<steps;t++){
            memcpy(x->data,frames.data()+lanes*k*t,ggml_nbytes(x));
            const auto start=std::chrono::steady_clock::now();
            for(int r=0;r<repeat;r++)check(ggml_graph_compute(g,&plan)==GGML_STATUS_SUCCESS,"compute");
            us+=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
            auto p=(float*)y->data;
            for(int i=0;i<count;i++)check(std::isfinite(p[i]),"nonfinite");
            if(repeat==1)memcpy(out[mode].data()+count*t,p,count*4);
            else check(!memcmp(out[mode].data()+count*t,p,count*4),"repeat mismatch");
        }
        check(gfa09_hits()==uint64_t(mode?repeat*steps:0),"dispatch");
        return us/repeat;
    };
    for(int i=0;i<5;i++)run(i,1);
    auto eq=[&](int a,int b){int n=0;for(int i=0;i<count*steps;i++)n+=!memcmp(&out[a][i],&out[b][i],4);return n;};
    printf("%s | %d uniform blocks | %d candidate visits vs %d Packed8 | Q8_K exact | %d worker(s)\n",argv[3],valid,valid*steps,valid*steps*8,threads);
    printf("Equal /%d | Shared-Packed %d | FoldPacked-Packed %d | FoldStock-Stock %d | Packed-Stock %d\n",count*steps,eq(1,2),eq(3,2),eq(4,0),eq(2,0));
    check(eq(1,2)==count*steps&&eq(3,2)==count*steps&&eq(4,0)==count*steps,"wrong score");
    double times[5][3];
    for(int p=0;p<3;p++)for(int i=0;i<5;i++){
        int id=p==0?i:p==1?4-i:(i+2)%5;
        times[id][p]=run(id,reps);
    }
    for(int i=0;i<5;i++) printf("%-11s us/%d frames | %.1f %.1f %.1f\n",names[i],steps,times[i][0],times[i][1],times[i][2]);
    for(auto pair:{std::pair<int,int>{2,3},{1,3},{0,4}}){
        double ratio[3];for(int p=0;p<3;p++)ratio[p]=times[pair.first][p]/times[pair.second][p];
        std::sort(ratio,ratio+3); printf("%s / %s time | median %.3fx | min %.3fx\n",names[pair.first],names[pair.second],ratio[1],ratio[0]);
    }
    if(pool)ggml_threadpool_free(pool);
    ggml_free(ctx);
}
CPP
GFA09_ROOT="$root" GFA09_BUILD="$t/out" bash "$t/scripts/build.sh" check
GGML_CPU_TILED_MM=1 GGML_CPU_TILED_MM_FORCE=0 DYLD_LIBRARY_PATH="$t/out:$b/bin" "$t/out/gfa09" "$m" "$a" "$part"
