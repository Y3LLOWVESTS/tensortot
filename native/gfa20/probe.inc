// Capture eight weight rows and 32 packed columns from three layers, once.
// Row-major Q8_K blocks and quantized weight bytes remain local to the run.
static int choice20;
static FILE *probe20;
static unsigned seen20[512];
uint64_t panel21(int,float *,const void *,const struct gfa10_input *);
void quad21(int,float *,const void *,const void *,int);
void configure20(int choice,const char *path) {
    choice20=choice;
    if(path){probe20=fopen(path,"wb");GGML_ASSERT(probe20);}
}
int finish20(void){
    if(!probe20)return 1;
    int status=fclose(probe20);probe20=NULL;return status==0;
}
static void capture20(const char *name,int q4,int n,int nb,int rb,int nr,const uint8_t *data) {
    int layer=-1;
    if(sscanf(name,"blk.%d.",&layer)!=1 || (layer!=0 && layer!=31 && layer!=63))return;
    int id=0;
    while(id<count12 && strcmp(table12[id].name,name))++id;
    if(id==count12 || seen20[id]++)return;
    GGML_ASSERT(n>=32 && nr>=8 && rb*8<=T13_TILE && sizeof(block_q8_K)==292);
    const uint32_t h[]={q4?4u:6u,(uint32_t)nb,(uint32_t)layer,(uint32_t)id};
    GGML_ASSERT(fwrite(h,sizeof h,1,probe20)==1);
    GGML_ASSERT(fwrite(data,rb,8,probe20)==8);
    for(int j=0;j<32;j++)GGML_ASSERT(fwrite(q12[j],sizeof(block_q8_K),nb,probe20)==(size_t)nb);
}

// Negative result means a correctness or input error. Positive values are
// measured microseconds. File reads and layout packing are outside the timer.
int screen21(const char *path,int kind,int candidate) {
    FILE *f=fopen(path,"rb");if(!f)return -1;
    uint32_t h[4];int samples=0;
    uint64_t elapsed=0;
    for(;;){
        size_t got=fread(h,1,sizeof h,f);
        if(!got && feof(f))break;
        if(got!=sizeof h || (h[0]!=4 && h[0]!=6)||!h[1]||h[1]>T13_NB)goto fail;
        int nb=(int)h[1],rb=nb*(h[0]==4?144:210);
        if(fread(tile12[0],rb,8,f)!=8)goto fail;
        for(int j=0;j<32;j++)if(fread(q12[j],sizeof(block_q8_K),nb,f)!=(size_t)nb)goto fail;
        if((int)h[0]!=kind)continue;
        ++samples;
        for(int l=0;l<32;l++)for(int b=0;b<nb;b++){
            struct gfa10_input *a=&a12[l/8][b];int j=l%8;
            const block_q8_K *v=&q12[l][b];
            memcpy(a->q[j],v->qs,256);a->d[j]=v->d;a->total[j]=0;
            for(int g=0;g<8;g++){
                a->group[j][g]=v->bsums[g*2]+v->bsums[g*2+1];
                a->total[j]+=a->group[j][g];
            }
        }
        float ref[8][32],out[8][32];
        for(int mode=0;mode<3;mode++){
            int use=mode==1 || (mode==2 && candidate);
            uint64_t begin=tt_now();
            for(int rep=0;rep<(mode==2?16:1);rep++)
            for(int i=0;i<8;i++){
                const void *row=tile12[0]+i*rb;
                float *target=mode?out[i]:ref[i];
                if(kind==4){
                    for(int j=0;j<32;j+=8)(use?panel21:gfa10_packed8)(nb,target+j,row,a12[j/8]);
                }else{
                    for(int j=0;j<32;j+=4)(use?quad21:next_q6x4)(nb,target+j,row,q12[j],T13_NB);
                }
            }
            if(mode==2)elapsed+=tt_now()-begin;
            if(mode && memcmp(ref,out,sizeof ref))goto fail;
        }
    }
    fclose(f);return samples>0 && elapsed>0 && elapsed<2147483647?(int)elapsed:-1;
fail:
    fclose(f);return -1;
}
