#if !defined(__AVX2__) || !defined(__FMA__)
#error GFA10 requires AVX2 and FMA
#endif

// One block of eight activations, with reusable integer sums and activation scales.
#include "layout.h"
_Static_assert(sizeof(block_q4_K) == 144 && sizeof(block_q8_K) == 292, "GFA10 block layout");
static inline unsigned gfa10_unit(const block_q4_K *w, unsigned *z) {
    uint32_t h[3];
    memcpy(h, w->scales, 12);
    *z = h[1] & 63u;
    return h[0] == 0x01010101u &&
           h[1] == (*z | ((*z >> 4) << 6))*0x01010101u &&
           h[2] == (1u | ((*z & 15u) << 4))*0x01010101u;
}
static inline __m256i gfa10_reduce8(const __m256i u[8]) {
    const __m256i lo = _mm256_hadd_epi32(_mm256_hadd_epi32(u[0],u[1]),_mm256_hadd_epi32(u[2],u[3]));
    const __m256i hi = _mm256_hadd_epi32(_mm256_hadd_epi32(u[4],u[5]),_mm256_hadd_epi32(u[6],u[7]));
    return _mm256_add_epi32(_mm256_permute2x128_si256(lo,hi,0x20),_mm256_permute2x128_si256(lo,hi,0x31));
}
// q4 <= 15, |q8| <=128. Each pair <=3840, sum of eight pairs <=30720,
// so the narrow sum is exact; widening once retains the native eight lanes.
static inline void gfa10_narrow(const block_q4_K *w, const struct gfa10_input *a, __m256i u[8]) {
    const __m256i mask = _mm256_set1_epi8(15);
    for (int g=0;g<4;++g) {
        const __m256i q = _mm256_loadu_si256((const __m256i *)(w->qs+32*g));
        const __m256i lo = _mm256_and_si256(q,mask);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q,4),mask);
        #pragma clang loop unroll(full)
        for(int l=0;l<8;++l) {
            const __m256i xl = _mm256_loadu_si256((const __m256i *)(a->q[l]+64*g));
            const __m256i xh = _mm256_loadu_si256((const __m256i *)(a->q[l]+64*g+32));
            const __m256i t = _mm256_add_epi16(_mm256_maddubs_epi16(lo,xl),_mm256_maddubs_epi16(hi,xh));
            u[l] = g==0?t:_mm256_add_epi16(u[l],t);
        }
    }
    #pragma clang loop unroll(full)
    for(int l=0;l<8;++l) u[l]=_mm256_madd_epi16(u[l],_mm256_set1_epi16(1));
}
// General block, same traversal. Group scales and minima are decoded once.
static inline void gfa10_general(const block_q4_K *w,const struct gfa10_input *a,__m256i u[8],__m128i v[8]) {
    uint32_t h[4];
    memcpy(h,w->scales,12);
    h[3]=((h[2]>>4)&0x0f0f0f0f)|(((h[1]>>6)&0x03030303)<<4);
    const uint32_t aux=h[1]&0x3f3f3f3f;
    h[1]=(h[2]&0x0f0f0f0f)|(((h[0]>>6)&0x03030303)<<4);
    h[2]=aux;h[0]&=0x3f3f3f3f;
    const __m256i ms=_mm256_cvtepu8_epi16(_mm_set_epi32(h[3],h[2],h[1],h[0]));
    const __m128i mins=_mm256_extracti128_si256(ms,1), sc=_mm256_castsi256_si128(ms);
    const __m256i scales=MM256_SET_M128I(sc,sc),mask=_mm256_set1_epi8(15);
    for(int l=0;l<8;++l) {
        u[l]=_mm256_setzero_si256();
        v[l]=_mm_madd_epi16(mins,_mm_loadu_si128((const __m128i *)a->group[l]));
    }
    for(int g=0;g<4;++g) {
        const __m256i q=_mm256_loadu_si256((const __m256i *)(w->qs+32*g));
        const __m256i lo=_mm256_and_si256(q,mask),hi=_mm256_and_si256(_mm256_srli_epi16(q,4),mask);
        const __m256i sl=_mm256_shuffle_epi8(scales,get_scale_shuffle_k4(2*g));
        const __m256i sh=_mm256_shuffle_epi8(scales,get_scale_shuffle_k4(2*g+1));
        #pragma clang loop unroll(full)
        for(int l=0;l<8;++l) {
            const __m256i p=_mm256_madd_epi16(sl,_mm256_maddubs_epi16(lo,_mm256_loadu_si256((const __m256i *)(a->q[l]+64*g))));
            const __m256i qh=_mm256_madd_epi16(sh,_mm256_maddubs_epi16(hi,_mm256_loadu_si256((const __m256i *)(a->q[l]+64*g+32))));
            u[l]=_mm256_add_epi32(u[l],_mm256_add_epi32(p,qh));
        }
    }
}
static inline int32_t gfa10_sum4(__m128i v) {
    v=_mm_add_epi32(v,_mm_shuffle_epi32(v,0x4e));
    v=_mm_add_epi32(v,_mm_shuffle_epi32(v,0xb1));
    return _mm_cvtsi128_si32(v);
}
// Return the observed count of uniform blocks; all blocks are evaluated once.
// Explicitly separate stock tile rounding from the historical vector-dot finish.
uint64_t gfa10_stock8(int nb,float *out,const void *vx,const struct gfa10_input *a,int general_only);
uint64_t gfa10_stock8(int nb,float *out,const void *vx,const struct gfa10_input *a,int general_only) {
    const block_q4_K *w=vx;
    __m256 acc=_mm256_setzero_ps();
    uint64_t simple=0;
    for(int b=0;b<nb;++b) {
        __m256i u[8], vv;
        unsigned z;
        if(!general_only && gfa10_unit(w+b,&z)) {
            ++simple;
            gfa10_narrow(w+b,a+b,u);
            vv=_mm256_mullo_epi32(_mm256_set1_epi32((int)z),_mm256_loadu_si256((const __m256i *)a[b].total));
        } else {
            __m128i v[8];
            gfa10_general(w+b,a+b,u,v);
            vv=_mm256_setr_epi32(gfa10_sum4(v[0]),gfa10_sum4(v[1]),gfa10_sum4(v[2]),gfa10_sum4(v[3]),
                                 gfa10_sum4(v[4]),gfa10_sum4(v[5]),gfa10_sum4(v[6]),gfa10_sum4(v[7]));
        }
        const float d=GGML_CPU_FP16_TO_FP32(w[b].d),m=GGML_CPU_FP16_TO_FP32(w[b].dmin);
        __m256 h=_mm256_mul_ps(_mm256_set1_ps(d),_mm256_cvtepi32_ps(gfa10_reduce8(u)));
        h=_mm256_fnmadd_ps(_mm256_set1_ps(m),_mm256_cvtepi32_ps(vv),h);
        acc=_mm256_fmadd_ps(h,_mm256_loadu_ps(a[b].d),acc);
    }
    _mm256_storeu_ps(out,acc);
    return simple;
}
uint64_t gfa10_packed8(int nb,float *out,const void *vx,const struct gfa10_input *a);
uint64_t gfa10_packed8(int nb,float *out,const void *vx,const struct gfa10_input *a) {
    const block_q4_K *w=vx;
    __m256 acc[8];__m128 minacc[8];
    for(int l=0;l<8;++l){acc[l]=_mm256_setzero_ps();minacc[l]=_mm_setzero_ps();}
    uint64_t simple=0;
    for(int b=0;b<nb;++b) {
        __m256i u[8];__m128i v[8];unsigned z;
        if(gfa10_unit(w+b,&z)) {
            ++simple;gfa10_narrow(w+b,a+b,u);
            const __m128i z8=_mm_set1_epi16((short)z);
            for(int l=0;l<8;++l) v[l]=_mm_madd_epi16(z8,_mm_loadu_si128((const __m128i *)a[b].group[l]));
        } else gfa10_general(w+b,a+b,u,v);
        const float d=GGML_CPU_FP16_TO_FP32(w[b].d),m=GGML_CPU_FP16_TO_FP32(w[b].dmin);
        for(int l=0;l<8;++l) {
            acc[l]=_mm256_fmadd_ps(_mm256_set1_ps(a[b].d[l]*d),_mm256_cvtepi32_ps(u[l]),acc[l]);
            minacc[l]=_mm_fmadd_ps(_mm_set1_ps(-a[b].d[l]*m),_mm_cvtepi32_ps(v[l]),minacc[l]);
        }
    }
    for(int l=0;l<8;++l) {
        __m128 f=_mm_add_ps(minacc[l],_mm_movehl_ps(minacc[l],minacc[l]));
        f=_mm_add_ss(f,_mm_movehdup_ps(f));
        out[l]=hsum_float_8(acc[l])+_mm_cvtss_f32(f);
    }
    return simple;
}
// Independent scalar comparison of lane contents, including maximum signed
// pair magnitudes and changes in both halves of the packed metadata.
int gfa10_integer_audit(void);
int gfa10_integer_audit(void) {
    for(int caseid=0;caseid<5;++caseid) {
        block_q4_K w;memset(&w,0,sizeof(w));
        struct gfa10_input a;memset(&a,0,sizeof(a));
        unsigned s[8],z[8],pred;
        for(int g=0;g<8;++g){s[g]=1;z[g]=caseid==0?0:63;}
        if(caseid==2)s[1]=63;
        if(caseid==3)z[6]=2;
        if(caseid==4)s[7]=42;
        for(int g=0;g<4;++g) {
            w.scales[g]=(uint8_t)(s[g]|((s[g+4]>>4)<<6));
            w.scales[4+g]=(uint8_t)(z[g]|((z[g+4]>>4)<<6));
            w.scales[8+g]=(uint8_t)((s[g+4]&15)|((z[g+4]&15)<<4));
        }
        for(int k=0;k<128;++k)w.qs[k]=caseid==1?255:(uint8_t)(k*37+caseid*17);
        for(int l=0;l<8;++l)for(int g=0;g<8;++g) {
            int sum=0;
            for(int k=0;k<32;++k) {
                int v=l==0?-128:l==1?127:((g*67+k*19+l*31)&255)-128;
                a.q[l][g*32+k]=(int8_t)v;sum+=v;
            }
            a.group[l][g]=(int16_t)sum;a.total[l]+=sum;
        }
        if((bool)gfa10_unit(&w,&pred)!=(caseid<2)||(caseid<2&&pred!=z[0]))return 0;
        __m256i u[8],n[8];__m128i v[8];
        gfa10_general(&w,&a,u,v);
        if(caseid<2)gfa10_narrow(&w,&a,n);
        for(int l=0;l<8;++l) {
            int32_t expect[8]={0},ev[4]={0},got[8],gv[4],gn[8];
            for(int g=0;g<8;++g) {
                for(int k=0;k<32;++k) {
                    const unsigned byte=w.qs[32*(g/2)+k],code=(g&1)?byte>>4:byte&15;
                    expect[k/4]+=(int32_t)(s[g]*code)*a.q[l][32*g+k];
                }
                ev[g/2]+=(int32_t)z[g]*a.group[l][g];
            }
            _mm256_storeu_si256((__m256i *)got,u[l]);_mm_storeu_si128((__m128i *)gv,v[l]);
            if(memcmp(expect,got,sizeof(got))||memcmp(ev,gv,sizeof(gv)))return 0;
            if(caseid<2){_mm256_storeu_si256((__m256i *)gn,n[l]);if(memcmp(expect,gn,sizeof(gn)))return 0;}
        }
    }
    return 1;
}
