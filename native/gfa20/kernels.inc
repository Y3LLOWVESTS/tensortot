
// Four columns per register group. Preserve Q4_K lane order and the
// reference's separate minimum accumulators. Always use general scales.
uint64_t panel21(int,float *,const void *,const struct gfa10_input *);
uint64_t panel21(int nb,float *out,const void *row,const struct gfa10_input *a){
    const block_q4_K *w=row;
    for(int base=0;base<8;base+=4){
        __m256 acc[4];__m128 minacc[4];
        for(int j=0;j<4;j++){acc[j]=_mm256_setzero_ps();minacc[j]=_mm_setzero_ps();}
        for(int b=0;b<nb;b++){
            uint32_t h[4];memcpy(h,w[b].scales,12);
            h[3]=((h[2]>>4)&0x0f0f0f0f)|(((h[1]>>6)&0x03030303)<<4);
            uint32_t aux=h[1]&0x3f3f3f3f;
            h[1]=(h[2]&0x0f0f0f0f)|(((h[0]>>6)&0x03030303)<<4);
            h[2]=aux;h[0]&=0x3f3f3f3f;
            const __m256i ms=_mm256_cvtepu8_epi16(_mm_set_epi32(h[3],h[2],h[1],h[0]));
            const __m128i mins=_mm256_extracti128_si256(ms,1),sc=_mm256_castsi256_si128(ms);
            const __m256i scales=MM256_SET_M128I(sc,sc),mask=_mm256_set1_epi8(15);
            __m256i u[4];
            for(int j=0;j<4;j++)u[j]=_mm256_setzero_si256();
            for(int g=0;g<4;g++){
                const __m256i q=_mm256_loadu_si256((const __m256i *)(w[b].qs+32*g));
                const __m256i lo=_mm256_and_si256(q,mask),hi=_mm256_and_si256(_mm256_srli_epi16(q,4),mask);
                const __m256i sl=_mm256_shuffle_epi8(scales,get_scale_shuffle_k4(2*g));
                const __m256i sh=_mm256_shuffle_epi8(scales,get_scale_shuffle_k4(2*g+1));
                #pragma clang loop unroll(full)
                for(int j=0;j<4;j++){
                    const int8_t *x=a[b].q[base+j]+64*g;
                    __m256i l=_mm256_madd_epi16(sl,_mm256_maddubs_epi16(lo,_mm256_loadu_si256((const __m256i*)x)));
                    __m256i r=_mm256_madd_epi16(sh,_mm256_maddubs_epi16(hi,_mm256_loadu_si256((const __m256i*)(x+32))));
                    u[j]=_mm256_add_epi32(u[j],_mm256_add_epi32(l,r));
                }
            }
            float d=GGML_CPU_FP16_TO_FP32(w[b].d),m=GGML_CPU_FP16_TO_FP32(w[b].dmin);
            for(int j=0;j<4;j++){
                int l=base+j;
                __m128i v=_mm_madd_epi16(mins,_mm_loadu_si128((const __m128i*)a[b].group[l]));
                acc[j]=_mm256_fmadd_ps(_mm256_set1_ps(a[b].d[l]*d),_mm256_cvtepi32_ps(u[j]),acc[j]);
                minacc[j]=_mm_fmadd_ps(_mm_set1_ps(-a[b].d[l]*m),_mm_cvtepi32_ps(v),minacc[j]);
            }
        }
        for(int j=0;j<4;j++){
            __m128 f=_mm_add_ps(minacc[j],_mm_movehl_ps(minacc[j],minacc[j]));
            f=_mm_add_ss(f,_mm_movehdup_ps(f));
            out[base+j]=hsum_float_8(acc[j])+_mm_cvtss_f32(f);
        }
    }
    return 0;
}

// Q6_K x four Q8_K columns. Same lane grouping, correction, FMA and horizontal
// reduction as the pinned ggml AVX2 dot. Only weight unpacking is shared.
void quad21(int nb,float *out,const void *row,const void *input,int stride);
void quad21(int nb,float *out,const void *row,const void *input,int stride) {
    const block_q6_K *x=row;
    const block_q8_K *y=input;
    __m256 acc[4];
    for(int l=0;l<4;l++)acc[l]=_mm256_setzero_ps();
    for(int b=0;b<nb;b++) {
        const float d=GGML_CPU_FP16_TO_FP32(x[b].d);
        const __m128i scales=_mm_loadu_si128((const __m128i *)x[b].scales);
        const __m256i scale16=_mm256_cvtepi8_epi16(scales);
        __m256i sum[4];
        for(int l=0;l<4;l++)sum[l]=_mm256_setzero_si256();
        #pragma clang loop unroll(full)
        for(int part=0;part<2;part++){
            const __m256i high=_mm256_loadu_si256((const __m256i *)(x[b].qh+32*part));
            #pragma clang loop unroll(full)
            for(int g=0;g<4;g++){
                const int group=part*4+g;
                const __m256i lo=_mm256_loadu_si256((const __m256i *)(x[b].ql+64*part+32*(g&1)));
                const __m256i nib=_mm256_and_si256(g<2?lo:_mm256_srli_epi16(lo,4),_mm256_set1_epi8(15));
                const __m256i hi=_mm256_and_si256(_mm256_srl_epi16(high,_mm_cvtsi32_si128(2*g)),_mm256_set1_epi8(3));
                const __m256i w=_mm256_or_si256(nib,_mm256_slli_epi16(hi,4));
                const __m256i sc=_mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales,get_scale_shuffle(group)));
                #pragma clang loop unroll(full)
                for(int l=0;l<4;l++){
                    const __m256i v=_mm256_loadu_si256((const __m256i *)(y[l*stride+b].qs+32*group));
                    const __m256i pair=_mm256_maddubs_epi16(w,v);
                    sum[l]=_mm256_add_epi32(sum[l],_mm256_madd_epi16(sc,pair));
                }
            }
        }
        for(int l=0;l<4;l++){
            const block_q8_K *v=y+l*stride+b;
            const __m256i sums=_mm256_loadu_si256((const __m256i *)v->bsums);
            const __m256i adj=_mm256_slli_epi32(_mm256_madd_epi16(sums,scale16),5);
            const __m256i val=_mm256_sub_epi32(sum[l],adj);
            acc[l]=_mm256_fmadd_ps(_mm256_set1_ps(v->d*d),_mm256_cvtepi32_ps(val),acc[l]);
        }
    }
    for(int l=0;l<4;l++)out[l]=hsum_float_8(acc[l]);
}
