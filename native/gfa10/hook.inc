#include "layout.h"
uint64_t gfa10_stock8(int nb,float *out,const void *vx,const struct gfa10_input *a,int general_only);
uint64_t gfa10_packed8(int nb,float *out,const void *vx,const struct gfa10_input *a);
static int gfa10_mode, gfa10_chunk;
static _Atomic uint64_t gfa10_calls, gfa10_blocks, gfa10_uniform, gfa10_rows;
void gfa10_set(int mode,int chunk) {
    gfa10_mode=mode;gfa10_chunk=chunk;
    atomic_store(&gfa10_calls,0);atomic_store(&gfa10_blocks,0);atomic_store(&gfa10_uniform,0);atomic_store(&gfa10_rows,0);
}
struct gfa10_stats gfa10_get(void) {
    return (struct gfa10_stats){atomic_load(&gfa10_calls),atomic_load(&gfa10_blocks),atomic_load(&gfa10_uniform),atomic_load(&gfa10_rows)};
}

static bool gfa10_mul_mat(const struct ggml_compute_params *params,struct ggml_tensor *dst) {
    const struct ggml_tensor *w=dst->src[0],*a=dst->src[1];
    if(!gfa10_mode||params->use_ref||w->extra||w->type!=GGML_TYPE_Q4_K||
       a->type!=GGML_TYPE_F32||dst->type!=GGML_TYPE_F32||
       a->ne[1]!=8||a->ne[2]!=1||a->ne[3]!=1||w->ne[2]!=1||w->ne[3]!=1||
       w->ne[0]!=a->ne[0]||w->ne[0]%256||w->ne[0]<=0||w->ne[0]>32768||
       w->ne[1]!=dst->ne[0]||w->ne[1]<=0||w->ne[1]>INT_MAX||
       dst->ne[1]!=8||dst->ne[2]!=1||dst->ne[3]!=1||
       !ggml_is_contiguous(w)||!ggml_is_contiguous(a)||!ggml_is_contiguous(dst)||
       ggml_get_op_params_i32(dst,1)==GGML_HINT_SRC0_IS_HADAMARD) return false;

    const size_t stride=ggml_row_size(GGML_TYPE_Q8_K,a->ne[0]);
    const int nb=(int)(w->ne[0]/256);
    const int ith=params->ith,nth=params->nth;
    const size_t prep_offset=(stride*8+63u) & ~(size_t)63u;
    if(!params->wdata||params->wsize<stride*8) return false;
    if(gfa10_mode!=GFA10_PACKED&&params->wsize<prep_offset+nb*sizeof(struct gfa10_input)) return false;
    char *q=params->wdata;
    // The original quantizer leaves sums unwritten for zero blocks. Initialize
    // them before quantizing to prevent stale/uninitialized scratch reads.
    const int b0=ith*nb/nth,b1=(ith+1)*nb/nth;
    for(int l=0;l<8;++l) {
        char *ptr=q+l*stride+(size_t)b0*sizeof(block_q8_K);
        memset(ptr,0,(size_t)(b1-b0)*sizeof(block_q8_K));
        quantize_row_q8_K((const float *)((const char *)a->data+l*a->nb[1])+256*b0,ptr,256*(b1-b0));
    }
    // Prepare each worker.s owned activation blocks once in the tiled work area.
    struct gfa10_input *prep=(struct gfa10_input *)(q+prep_offset);
    if(gfa10_mode!=GFA10_PACKED) {
        for(int b=b0;b<b1;++b)for(int l=0;l<8;++l) {
            const block_q8_K *v=(const block_q8_K *)(q+l*stride)+b;
            memcpy(prep[b].q[l],v->qs,256);prep[b].d[l]=v->d;
            int32_t total=0;
            for(int g=0;g<8;++g) {
                const int16_t s=(int16_t)(v->bsums[2*g]+v->bsums[2*g+1]);
                prep[b].group[l][g]=s;total+=s;
            }
            prep[b].total[l]=total;
        }
    }
    ggml_barrier(params->threadpool);
    // Small row chunks keep workers near the same mapped file range. Use
    // contiguous ownership as a selectable control; no additional visits.
    const int64_t nrow=w->ne[1],tile=gfa10_chunk>0?gfa10_chunk:(nrow+nth-1)/nth;
    uint64_t rows=0,uniform=0;
    for(int64_t base=tile*ith;base<nrow;base+=tile*nth) {
        const int64_t end=MIN(base+tile,nrow);
        for(int64_t r=base;r<end;++r) {
            const char *row=(const char *)w->data+r*w->nb[1];
            float score[8];
            if(gfa10_mode==GFA10_PACKED) {
                for(int l=0;l<8;++l) ggml_vec_dot_q4_K_q8_K((int)w->ne[0],score+l,0,row,0,q+l*stride,0,1);
            } else if(gfa10_mode==GFA10_FOLD_PACKED) {
                uniform+=gfa10_packed8(nb,score,row,prep);
            } else {
                uniform+=gfa10_stock8(nb,score,row,prep,gfa10_mode==GFA10_GENERAL);
            }
            for(int l=0;l<8;++l) ((float *)((char *)dst->data+l*dst->nb[1]))[r]=score[l];
            ++rows;
        }
    }
    if(ith==0) atomic_fetch_add_explicit(&gfa10_calls,1,memory_order_relaxed);
    atomic_fetch_add_explicit(&gfa10_rows,rows,memory_order_relaxed);
    atomic_fetch_add_explicit(&gfa10_blocks,rows*(uint64_t)nb*(gfa10_mode==GFA10_PACKED?8:1),memory_order_relaxed);
    atomic_fetch_add_explicit(&gfa10_uniform,uniform,memory_order_relaxed);
    return true;
}
