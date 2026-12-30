// One owner (worker zero) issues reads. Only the I/O worker touches the
// pending destination until join/wait. The caller owns the cache slots.
#include <time.h>
enum { TT_SLOTS=64 };
static struct tt_stats metrics;
static uint64_t tt_now(void) {
    struct timespec t;
    GGML_ASSERT(!clock_gettime(CLOCK_MONOTONIC,&t));
    return (uint64_t)t.tv_sec*1000000u + (uint64_t)t.tv_nsec/1000u;
}

struct tt_slot { int tensor; uint64_t cost; size_t size; uint8_t *data; };
static struct tt_slot slots19[TT_SLOTS];
static unsigned budget19;
static bool collecting19;
static const uint8_t *first19;
static unsigned weakest19(void) {
    unsigned k=0;
    for(unsigned i=1;i<metrics.slots;i++)if(slots19[i].cost<slots19[k].cost)k=i;
    return k;
}
static void retain19(int tensor,size_t size,uint64_t cost) {
    if(!collecting19 || !budget19)return;
    unsigned i=metrics.slots;
    if(i==budget19) {
        i=weakest19();
        if(cost<=slots19[i].cost)return;
    } else {
        slots19[i].data=malloc(T13_TILE);
        if(!slots19[i].data){budget19=i;return;}
        ++metrics.slots;
    }
    memcpy(slots19[i].data,tile12[0],size);
    slots19[i].tensor=tensor;slots19[i].size=size;slots19[i].cost=cost;
}
static const uint8_t *lookup19(int tensor,size_t size) {
    if(!collecting19)for(unsigned i=0;i<metrics.slots;i++){
        if(slots19[i].tensor!=tensor)continue;
        GGML_ASSERT(slots19[i].size==size);
        metrics.served+=size;
        return slots19[i].data;
    }
    return NULL;
}
void tt_decode(unsigned slots) {
    collecting19=false;
    while(metrics.slots>slots){
        unsigned i=weakest19();
        free(slots19[i].data);
        --metrics.slots;
        if(i!=metrics.slots)slots19[i]=slots19[metrics.slots];
    }
}
struct tt_pump {
    pthread_mutex_t lock;
    pthread_cond_t event;
    pthread_t worker;
    bool live, pending, stop;
    uint64_t cost;
    struct t13_job job;
};
static struct tt_pump io19={.lock=PTHREAD_MUTEX_INITIALIZER,.event=PTHREAD_COND_INITIALIZER};
static void *reader19(void *unused) {
    (void)unused;
    pthread_mutex_lock(&io19.lock);
    for(;;){
        while(!io19.pending&&!io19.stop)pthread_cond_wait(&io19.event,&io19.lock);
        if(io19.stop)break;
        struct t13_job job=io19.job;
        pthread_mutex_unlock(&io19.lock);
        uint64_t start=tt_now();
        t13_read(&job);
        uint64_t dt=tt_now()-start;
        pthread_mutex_lock(&io19.lock);
        io19.cost=dt;
        io19.pending=false;
        pthread_cond_signal(&io19.event);
    }
    pthread_mutex_unlock(&io19.lock);
    return NULL;
}
static void submit19(struct t13_job job) {
    pthread_mutex_lock(&io19.lock);
    GGML_ASSERT(io19.live&&!io19.pending);
    io19.job=job;io19.pending=true;
    metrics.streamed+=job.n;++metrics.jobs;
    pthread_cond_signal(&io19.event);
    pthread_mutex_unlock(&io19.lock);
}
static uint64_t wait19(void) {
    pthread_mutex_lock(&io19.lock);
    while(io19.pending)pthread_cond_wait(&io19.event,&io19.lock);
    uint64_t cost=io19.cost;
    pthread_mutex_unlock(&io19.lock);
    return cost;
}
void tt_open(unsigned slots) {
    GGML_ASSERT(slots<=TT_SLOTS&&!resident13);
    memset(&metrics,0,sizeof metrics);
    budget19=(flags_next&TT_CACHE)?slots:0;
    collecting19=budget19>0;
    if(flags_next&TT_FLOW){
        io19.stop=false;
        GGML_ASSERT(!pthread_create(&io19.worker,NULL,reader19,NULL));
        io19.live=true;
    }
}
struct tt_stats tt_counters(void) {return metrics;}
void tt_close(void) {
    if(io19.live){
        pthread_mutex_lock(&io19.lock);
        GGML_ASSERT(!io19.pending);
        io19.stop=true;
        pthread_cond_signal(&io19.event);
        pthread_mutex_unlock(&io19.lock);
        GGML_ASSERT(!pthread_join(io19.worker,NULL));
        io19.live=false;
    }
    tt_decode(0);
}
