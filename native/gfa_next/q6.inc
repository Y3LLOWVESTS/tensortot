
// Q6_K x four Q8_K columns. Same lane grouping, correction, FMA and horizontal
// reduction as the pinned ggml AVX2 dot. Only weight unpacking is shared.
void next_q6x4(int nb,float *out,const void *row,const void *input,int stride);
void next_q6x4(int nb,float *out,const void *row,const void *input,int stride) {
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
        for(int part=0;part<2;part++){
            const __m256i high=_mm256_loadu_si256((const __m256i *)(x[b].qh+32*part));
            for(int g=0;g<4;g++){
                const int group=part*4+g;
                const __m256i lo=_mm256_loadu_si256((const __m256i *)(x[b].ql+64*part+32*(g&1)));
                const __m256i nib=_mm256_and_si256(g<2?lo:_mm256_srli_epi16(lo,4),_mm256_set1_epi8(15));
                const __m256i hi=_mm256_and_si256(_mm256_srl_epi16(high,_mm_cvtsi32_si128(2*g)),_mm256_set1_epi8(3));
                const __m256i w=_mm256_or_si256(nib,_mm256_slli_epi16(hi,4));
                const __m256i sc=_mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales,get_scale_shuffle(group)));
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
