#include "layout.h"
#include "stream.h"
#include "options.h"
#include <unistd.h>
#include <errno.h>
#include <pthread.h>
#include <fcntl.h>

// One CPU graph at a time. The harness binds this private backend to one GGUF.
uint64_t gfa10_packed8(int,float *,const void *,const struct gfa10_input *);
void next_q6x4(int,float *,const void *,const void *,int);
enum { T13_TILE=6*1024*1024, T13_NB=128, T13_MAX=256 };
static unsigned flags_next;
static uint64_t reuses_next, packs_next;
static bool reuse_next;
static int cached_layer=-1,cached_kind,cached_cols;
static _Alignas(64) float cached_input[5120*T13_MAX];
void next_config(unsigned flags){
    flags_next=flags;cached_layer=-1;reuses_next=0;packs_next=0;reuse_next=false;
}
uint64_t next_reuses(void){return reuses_next;}
uint64_t next_packs(void){return packs_next;}
struct t13_range { char name[GGML_MAX_NAME]; uint64_t off; int k,rows,type; };
static struct t13_range table12[512];
static uint64_t last_sweep[512];
static int count12, resident13, fd12=-1;
static uint64_t calls12, bytes12, folds13;
static _Alignas(64) uint8_t tile12[2][T13_TILE];
static _Alignas(64) block_q8_K q12[T13_MAX][T13_NB];
static _Alignas(64) struct gfa10_input a12[T13_MAX/8][T13_NB];
void t13_init(int fd,int resident){
    resident13=resident;folds13=0;fd12=fd;count12=0;calls12=bytes12=0;
    memset(last_sweep,0,sizeof last_sweep);
}
void t13_add(const char *name,uint64_t off,int k,int rows,int type){
    GGML_ASSERT(count12<512&&strlen(name)<GGML_MAX_NAME);
    struct t13_range *r=&table12[count12++];
    strcpy(r->name,name);r->off=off;r->k=k;r->rows=rows;r->type=type;
}
uint64_t t13_calls(void){return calls12;}
uint64_t t13_bytes(void){return bytes12;}
uint64_t t13_folds(void){return folds13;}
struct t13_job {uint8_t *dst;uint64_t off;size_t n;};
static void *t13_read(void *p){
    struct t13_job j=*(struct t13_job*)p;
    while(j.n){
        ssize_t n=pread(fd12,j.dst,j.n,(off_t)j.off);
        if(n<0&&errno==EINTR)continue;
        GGML_ASSERT(n>0);j.n-=n;j.dst+=n;j.off+=n;
    }
    return NULL;
}
static bool t13_mul(const struct ggml_compute_params *p,struct ggml_tensor *dst){
    const struct ggml_tensor *w=dst->src[0],*a=dst->src[1];
    if(fd12<0||p->use_ref||w->extra||(w->type!=GGML_TYPE_Q4_K&&w->type!=GGML_TYPE_Q6_K)||
       a->type!=GGML_TYPE_F32||dst->type!=GGML_TYPE_F32||
       w->ne[0]!=a->ne[0]||w->ne[0]<=0||w->ne[0]>T13_NB*256||w->ne[0]%256||
       a->ne[1]<=0||a->ne[1]>T13_MAX||w->ne[1]!=dst->ne[0]||a->ne[1]!=dst->ne[1]||
       !ggml_is_matrix(w)||!ggml_is_matrix(a)||!ggml_is_matrix(dst)||
       !ggml_is_contiguous(w)||!ggml_is_contiguous(a)||!ggml_is_contiguous(dst))return false;
    const int k=(int)w->ne[0],nb=k/256,n=(int)a->ne[1],nr=(int)w->ne[1];
    const struct t13_range *r=NULL;
    for(int i=0;i<count12;++i)if(!strcmp(w->name,table12[i].name)){r=table12+i;break;}
    if(!r||r->type!=(int)w->type||r->k!=k||r->rows!=nr)return false;
    const bool q4=w->type==GGML_TYPE_Q4_K;
    const int me=p->ith,nt=p->nth,rb=nb*(q4?144:210),step=resident13?nr:T13_TILE/rb;
    GGML_ASSERT(w->nb[1]==(size_t)rb&&sizeof(block_q8_K)==292);
    // Share the immediately preceding gate/up packing only after comparing
    // all activation bits. A graph allocator can recycle a source pointer.
    if(flags_next&NEXT_REUSE){
        if(!me){
            int layer=-1,kind=0;
            if(q4 && k==5120 && nr==25600 && sscanf(w->name,"blk.%d.",&layer)==1){
                if(strstr(w->name,".ffn_gate.weight"))kind=1;
                if(strstr(w->name,".ffn_up.weight"))kind=2;
            }
            const size_t size=(size_t)n*k*sizeof(float);
            reuse_next=kind && layer>=0 && cached_layer==layer && cached_kind!=kind &&
                       cached_cols==n && !memcmp(a->data,cached_input,size);
            cached_layer=-1;
            if(reuse_next)++reuses_next;
            else if(kind){
                memcpy(cached_input,a->data,size);
                cached_layer=layer;cached_kind=kind;cached_cols=n;
            }
        }
        ggml_barrier(p->threadpool);
    }
    if(!reuse_next)for(int b=me;b<nb;b+=nt)for(int l=0;l<n;++l){
        block_q8_K *v=&q12[l][b];
        memset(v,0,sizeof *v);
        quantize_row_q8_K((const float*)a->data+l*k+b*256,v,256);
        if(!q4||l>=8*(n/8))continue;
        struct gfa10_input *z=&a12[l/8][b];int j=l%8;
        memcpy(z->q[j],v->qs,256);z->d[j]=v->d;z->total[j]=0;
        for(int h=0;h<8;++h){
            z->group[j][h]=(int16_t)(v->bsums[2*h]+v->bsums[2*h+1]);
            z->total[j]+=z->group[j][h];
        }
    }
    if(!me){
        const uint64_t sweep=1+calls12/(uint64_t)count12;
        GGML_ASSERT(last_sweep[r-table12]!=sweep);
        last_sweep[r-table12]=sweep;
        struct t13_job first={tile12[0],r->off,(size_t)MIN(step,nr)*rb};
        if(!resident13)t13_read(&first);
        if(q4&&n>=8)++folds13;
        if(!q4&&n>=4&&(flags_next&NEXT_PACK))++packs_next;
        ++calls12;bytes12+=(uint64_t)rb*nr;
    }
    ggml_barrier(p->threadpool);
    for(int base=0,idx=0;base<nr;base+=step,idx^=1){
        int rows=MIN(step,nr-base);
        pthread_t reader;bool started=false;struct t13_job next;
        if(!me&&base+rows<nr){
            next=(struct t13_job){tile12[1-idx],r->off+(uint64_t)(base+rows)*rb,(size_t)MIN(step,nr-base-rows)*rb};
            started=pthread_create(&reader,NULL,t13_read,&next)==0;
            if(!started)t13_read(&next);
        }
        const int panel=(flags_next&NEXT_PANEL)?16:n;
        for(int col=0;col<n;col+=panel)
        for(int i=rows*me/nt;i<rows*(me+1)/nt;++i){
            const uint8_t *row=(resident13?(const uint8_t*)w->data:tile12[idx])+(size_t)i*rb;
            float *out=(float*)dst->data+base+i;
            int l=col,end=MIN(col+panel,n);
            for(;q4&&l+8<=end;l+=8){
                float s[8];gfa10_packed8(nb,s,row,a12[l/8]);
                for(int j=0;j<8;++j)out[(l+j)*nr]=s[j];
            }
            for(;!q4&&(flags_next&NEXT_PACK)&&l+4<=end;l+=4){
                float s[4];next_q6x4(nb,s,row,q12[l],T13_NB);
                for(int j=0;j<4;++j){
                    if(!base&&!i&&!l){
                        float ref;
                        ggml_vec_dot_q6_K_q8_K(k,&ref,0,row,0,q12[l+j],0,1);
                        GGML_ASSERT(!memcmp(&ref,s+j,sizeof ref));
                    }
                    out[(l+j)*nr]=s[j];
                }
            }
            for(;l<end;++l)(q4?ggml_vec_dot_q4_K_q8_K:ggml_vec_dot_q6_K_q8_K)(k,out+l*nr,0,row,0,q12[l],0,1);
        }
        if(started)GGML_ASSERT(!pthread_join(reader,NULL));
        ggml_barrier(p->threadpool);
    }
    return true;
}
