void gfa09_dot8(int n, float *out, const void *vx, const void *vy, size_t stride);
void gfa09_set_mode(int mode);
uint64_t gfa09_hits(void);
uint64_t gfa09_checks(void);
static int gfa09_mode;
static _Atomic uint64_t gfa09_hit_count;
static _Atomic uint64_t gfa09_check_count;
void gfa09_set_mode(int mode) {
    gfa09_mode = mode;
    atomic_store_explicit(&gfa09_hit_count, 0, memory_order_relaxed);
    atomic_store_explicit(&gfa09_check_count, 0, memory_order_relaxed);
}
uint64_t gfa09_hits(void) { return atomic_load_explicit(&gfa09_hit_count, memory_order_relaxed); }
uint64_t gfa09_checks(void) { return atomic_load_explicit(&gfa09_check_count, memory_order_relaxed); }

static bool gfa09_mul_mat(const struct ggml_compute_params *params, struct ggml_tensor *dst) {
    const struct ggml_tensor *w = dst->src[0], *a = dst->src[1];
    if (!gfa09_mode || params->use_ref || w->extra != NULL || w->type != GGML_TYPE_Q4_K ||
        a->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        a->ne[1] != 8 || w->ne[2] != 1 || w->ne[3] != 1 ||
        a->ne[2] != 1 || a->ne[3] != 1 || w->ne[0] != a->ne[0] ||
        w->ne[0] % 256 || w->ne[0] > INT_MAX || w->ne[1] != dst->ne[0] ||
        dst->ne[1] != 8 || !ggml_is_contiguous(w) || !ggml_is_contiguous(a) ||
        !ggml_is_contiguous(dst) || ggml_get_op_params_i32(dst, 1) == GGML_HINT_SRC0_IS_HADAMARD)
        return false;
    const size_t stride = ggml_row_size(GGML_TYPE_Q8_K, a->ne[0]);
    if (params->wsize < 8*stride || !params->wdata) return false;
    char *q = params->wdata;
    const int ith = params->ith, nth = params->nth;
    for (int l = ith; l < 8; l += nth)
        quantize_row_q8_K((const float *)((const char *)a->data + l*a->nb[1]), q + l*stride, a->ne[0]);
    ggml_barrier(params->threadpool);
    const int64_t start = w->ne[1]*ith/nth, end = w->ne[1]*(ith+1)/nth;
    for (int64_t r = start; r < end; ++r) {
        float scores[8];
        const char *row = (const char *)w->data + r*w->nb[1];
        if (gfa09_mode == 1) {
            gfa09_dot8((int)w->ne[0], scores, row, q, stride);
        } else {
            for (int l = 0; l < 8; ++l)
                ggml_vec_dot_q4_K_q8_K((int)w->ne[0], &scores[l], 0, row, 0, q+l*stride, 0, 1);
        }
        if (gfa09_mode == 1 && r == start) {
            for (int l = 0; l < 8; ++l) {
                float ref;
                ggml_vec_dot_q4_K_q8_K((int)w->ne[0], &ref, 0, row, 0, q+l*stride, 0, 1);
                GGML_ASSERT(memcmp(&ref, &scores[l], sizeof(float)) == 0);
            }
            atomic_fetch_add_explicit(&gfa09_check_count, 8, memory_order_relaxed);
        }
        for (int l = 0; l < 8; ++l)
            ((float *)((char *)dst->data + l*dst->nb[1]))[r] = scores[l];
    }
    if (ith == 0) atomic_fetch_add_explicit(&gfa09_hit_count, 1, memory_order_relaxed);
    return true;
}
