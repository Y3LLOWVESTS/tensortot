#if !defined(__AVX2__) || !defined(__FMA__)
#error GFA09 requires native AVX2 and FMA
#endif

// Native Q4_K x Q8_K: share unpacked weight groups, preserve the stock x86
// dot's integer lanes, per-block scale/min FMAs and horizontal reduction.
void gfa09_dot8(int n, float *out, const void *vx, const void *vy, size_t stride);
void gfa09_dot8(int n, float *out, const void *vx, const void *vy, size_t stride) {
    const block_q4_K *x = vx;
    const char *y = vy;
    const __m256i mask = _mm256_set1_epi8(15);
    __m256 acc[8];
    __m128 acc_m[8];
    for (int l = 0; l < 8; ++l) {
        acc[l] = _mm256_setzero_ps();
        acc_m[l] = _mm_setzero_ps();
    }
    for (int i = 0; i < n / QK_K; ++i) {
        uint32_t u[4];
        memcpy(u, x[i].scales, 12);
        u[3] = ((u[2] >> 4) & 0x0f0f0f0f) | (((u[1] >> 6) & 0x03030303) << 4);
        const uint32_t aux = u[1] & 0x3f3f3f3f;
        u[1] = (u[2] & 0x0f0f0f0f) | (((u[0] >> 6) & 0x03030303) << 4);
        u[2] = aux;
        u[0] &= 0x3f3f3f3f;
        const __m256i ms = _mm256_cvtepu8_epi16(_mm_set_epi32(u[3], u[2], u[1], u[0]));
        const __m128i mins = _mm256_extracti128_si256(ms, 1);
        const __m128i sc = _mm256_extracti128_si256(ms, 0);
        const __m256i scales = MM256_SET_M128I(sc, sc);
        __m256i wlo[4], whi[4], slo[4], shi[4];
        for (int j = 0; j < 4; ++j) {
            const __m256i bits = _mm256_loadu_si256((const __m256i *)(x[i].qs + 32*j));
            wlo[j] = _mm256_and_si256(bits, mask);
            whi[j] = _mm256_and_si256(_mm256_srli_epi16(bits, 4), mask);
            slo[j] = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j));
            shi[j] = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j+1));
        }
        const float wd = GGML_CPU_FP16_TO_FP32(x[i].d);
        const float wm = GGML_CPU_FP16_TO_FP32(x[i].dmin);
        for (int l = 0; l < 8; ++l) {
            const block_q8_K *a = (const block_q8_K *)(y + l*stride) + i;
            const float d = a->d * wd;
            const float dmin = -a->d * wm;
            const __m256i sums = _mm256_loadu_si256((const __m256i *)a->bsums);
            const __m128i s = _mm_hadd_epi16(_mm256_extracti128_si256(sums, 0), _mm256_extracti128_si256(sums, 1));
            acc_m[l] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(_mm_madd_epi16(mins, s)), acc_m[l]);
            __m256i sumi = _mm256_setzero_si256();
            for (int j = 0; j < 4; ++j) {
                const __m256i al = _mm256_loadu_si256((const __m256i *)(a->qs + 64*j));
                const __m256i ah = _mm256_loadu_si256((const __m256i *)(a->qs + 64*j + 32));
                const __m256i pl = _mm256_madd_epi16(slo[j], _mm256_maddubs_epi16(wlo[j], al));
                const __m256i ph = _mm256_madd_epi16(shi[j], _mm256_maddubs_epi16(whi[j], ah));
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(pl, ph));
            }
            acc[l] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[l]);
        }
    }
    for (int l = 0; l < 8; ++l) {
        __m128 m = _mm_add_ps(acc_m[l], _mm_movehl_ps(acc_m[l], acc_m[l]));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        out[l] = hsum_float_8(acc[l]) + _mm_cvtss_f32(m);
    }
}
