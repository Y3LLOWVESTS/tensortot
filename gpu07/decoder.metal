#include <metal_stdlib>
using namespace metal;

// Host-visible header is 132 words. Keys and values follow, in TT40 order.
struct Arena {
    uint stop, count, fault, ids[129];
    float key[221184], val[221184];
    float x[288], z[768], qkv[864];
    float scale[9];
    int qx[288];
    float high[471];
    uint row[471];
    int digits[288], hidden[768];
    float dscale[9], hscale[24];
};
struct Step { uint pos, layer; };
#define STATE device Arena &a [[buffer(0)]], constant Step &p [[buffer(1)]]
#define LANE uint i [[thread_index_in_threadgroup]]
#define GROUP uint g [[threadgroup_position_in_grid]]
#define SYNC threadgroup_barrier(mem_flags::mem_threadgroup)

// One group. Reproduce Dense's sixteen independent RMS sums.
inline void normalize02(device Arena &a, constant Step &p,
                        device const float *emb, device const float *norm,
                        uint i, uint index, threadgroup float *v,
                        threadgroup float *sums, threadgroup float *inv) {
    if (a.stop) return;
    for(uint j=i;j<288;j+=64) {
        float x=index==0 ? emb[288*a.ids[p.pos]+j] : a.x[j];
        if(index==0) a.x[j]=x;
        v[j]=x;
    }
    SYNC;
    if(i<16){
        float s=0;
        for(uint j=i;j<288;j+=16) s+=v[j]*v[j];
        sums[i]=s;
    }
    SYNC;
    if(i==0){
        float s=0;
        for(uint j=0;j<16;j++) s+=sums[j];
        inv[0]=1.0f/sqrt(s/288.0f+1e-5f);
    }
    SYNC;
    for(uint j=i;j<288;j+=64){
        float r=v[j]*inv[0]*norm[index*288+j];
        if(index==12) v[j]=r; else a.z[j]=r;
    }
    if(index!=12) return;
    SYNC;
    if(i<9){
        float peak=0;
        for(uint j=0;j<32;j++) peak=max(peak,abs(v[i*32+j]));
        sums[i]=peak/127.0f;
        a.scale[i]=sums[i];
    }
    SYNC;
    for(uint j=i;j<288;j+=64){
        float d=sums[j/32];
        float f=v[j]*(d>0.0f ? 1.0f/d : 0.0f);
        a.qx[j]=int(clamp(round(f),-127.0f,127.0f));
    }
}

kernel void rms02(STATE, device const float *emb [[buffer(2)]],
                  device const float *norm [[buffer(3)]], LANE) {
    threadgroup float v[288], sums[16], inv[1];
    normalize02(a,p,emb,norm,i,2*p.layer,v,sums,inv);
}
kernel void ffnorm02(STATE, device const float *emb [[buffer(2)]],
                     device const float *norm [[buffer(3)]], LANE) {
    threadgroup float v[288], sums[16], inv[1];
    normalize02(a,p,emb,norm,i,2*p.layer+1,v,sums,inv);
}

// Each lane owns one fixed coordinate modulo 16. Four rows per group.
// The two layouts differ only in how the constant coefficients are loaded.
#if PACKED
#define MAT device const uchar *w
#else
#define MAT device const float *w
#endif
inline float part02(MAT, device const float *d, device const float *x,
                    uint off, uint n, uint lane) {
    float s=0;
    for(uint j=0;j<n;j++){
        uint b=off+j;
#if PACKED
        uint code=w[b*16+lane];
        float lo=d[b]*float(int(code&15u)-8);
        float hi=d[b]*float(int(code>>4)-8);
#else
        float lo=w[b*32+lane];
        float hi=w[b*32+16+lane];
#endif
        s+=lo*x[j*32+lane];
        s+=hi*x[j*32+16+lane];
    }
    return s;
}
inline float fold02(threadgroup const float *s){
    float r=0;
    for(uint j=0;j<16;j++) r+=s[j];
    return r;
}
#define MATRIX STATE, MAT [[buffer(4)]], device const float *d [[buffer(5)]], LANE, GROUP
#define START if(a.stop) return; uint lane=i%16, row=g*4+i/16, base=p.layer*31104
kernel void qkv02(MATRIX){
    START;
    threadgroup float buf[64];
    buf[i]=part02(w,d,a.z,base+row*9,9,lane);
    SYNC;
    if(lane==0) a.qkv[row]=fold02(buf+i);
}
kernel void out02(MATRIX){
    START;
    threadgroup float buf[64];
    buf[i]=part02(w,d,a.z,base+7776+row*9,9,lane);
    SYNC;
    if(lane==0) a.x[row]+=fold02(buf+i);
}
kernel void gate02(MATRIX){
    START;
    threadgroup float gu[128];
    uint b=base+10368+row*9;
    gu[i]=part02(w,d,a.z,b,9,lane);
    gu[i+64]=part02(w,d,a.z,b+6912,9,lane);
    SYNC;
    if(lane==0){
        float u=fold02(gu+i);
        a.qkv[row]=(u/(1.0f+exp(-u)))*fold02(gu+i+64);
    }
}
kernel void down02(MATRIX){
    START;
    threadgroup float buf[64];
    buf[i]=part02(w,d,a.qkv,base+24192+row*24,24,lane);
    SYNC;
    if(lane==0) a.x[row]+=fold02(buf+i);
}

// One group per head. The current position is shared locally and older
// positions are read only from previous serial dispatches.
kernel void att02(STATE, device const float2 *rot [[buffer(6)]], LANE, GROUP){
    if(a.stop) return;
    threadgroup float q[48], k[48], v[48], att[128], stats[2];
    uint t=p.pos, h=g*48, start=p.layer*128*288+h;
    if(i<24){
        float2 r=rot[t*24+i];
        uint j=2*i, u=h+j;
        float x=a.qkv[u], y=a.qkv[u+1];
        q[j]=x*r.y-y*r.x; q[j+1]=x*r.x+y*r.y;
        x=a.qkv[288+u]; y=a.qkv[289+u];
        k[j]=x*r.y-y*r.x; k[j+1]=x*r.x+y*r.y;
    }
    if(i<48) v[i]=a.qkv[576+h+i];
    SYNC;
    if(i<48){
        a.key[start+t*288+i]=k[i];
        a.val[start+t*288+i]=v[i];
    }
    for(uint pos=i;pos<=t;pos+=64){
        float s=0;
        for(uint j=0;j<16;j++){
            float r=0;
            for(uint f=j;f<48;f+=16)
                r+=q[f]*(pos==t ? k[f] : a.key[start+pos*288+f]);
            s+=r;
        }
        att[pos]=s/sqrt(48.0f);
    }
    SYNC;
    if(i==0){
        float top=att[0];
        for(uint j=1;j<=t;j++) top=max(top,att[j]);
        stats[0]=top;
    }
    SYNC;
    for(uint j=i;j<=t;j+=64) att[j]=exp(att[j]-stats[0]);
    SYNC;
    if(i==0){
        float total=0;
        for(uint j=0;j<=t;j++) total+=att[j];
        stats[1]=total;
    }
    SYNC;
    for(uint j=i;j<=t;j+=64) att[j]/=stats[1];
    SYNC;
    if(i<48){
        float r=0;
        for(uint j=0;j<t;j++) r+=att[j]*a.val[start+j*288+i];
        a.z[h+i]=r+att[t]*v[i];
    }
}

// All 15072 distinct output rows, Q8 x Q8 with widened integer accumulation.
// Each group publishes one winner. Row order is first vocabulary occurrence.
kernel void head02(STATE, device const char4 *codes [[buffer(7)]],
                   device const float *d [[buffer(8)]], LANE, GROUP){
    if(a.stop) return;
    uint r=g*32+i;
    float s=0;
    for(uint b=0;b<9;b++){
        int4 acc=int4(0);
        for(uint j=0;j<8;j++){
            uint m=b*8+j, u=m*4;
            int4 x=int4(a.qx[u],a.qx[u+1],a.qx[u+2],a.qx[u+3]);
            acc+=int4(codes[m*15072+r])*x;
        }
        s+=float(acc.x+acc.y+acc.z+acc.w)*(d[b*15072+r]*a.scale[b]);
    }
    threadgroup float vals[32];
    vals[i]=s;
    SYNC;
    if(i==0){
        uint best=0;
        bool good=true;
        for(uint j=0;j<32;j++){
            good=good && isfinite(vals[j]);
            if(vals[j]>vals[best]) best=j;
        }
        a.high[g]=vals[best];
        a.row[g]=good ? g*32+best : 15072u;
    }
}
kernel void pick02(STATE, device const uint *first [[buffer(9)]], LANE){
    if(a.stop) return;
    threadgroup float vals[64];
    threadgroup uint rows[64];
    uint best=i;
    bool good=true;
    for(uint j=i;j<471;j+=64){
        good=good && a.row[j]<15072;
        if(a.high[j]>a.high[best]) best=j;
    }
    vals[i]=a.high[best];
    rows[i]=good ? a.row[best] : 15072u;
    SYNC;
    if(i==0){
        best=0;
        for(uint j=0;j<64;j++){
            if(rows[j]>=15072){ a.fault=1; a.stop=1; return; }
            if(vals[j]>vals[best] || (vals[j]==vals[best] && rows[j]<rows[best])) best=j;
        }
        uint id=first[rows[best]];
        a.ids[p.pos+1]=id;
        a.count+=1;
        if(id==2) a.stop=1;
    }
}

// Flow: first-layer stateless projection reuse, causal prefix elision,
// and an integer activation handoff for the full FFN.
#define HOT device const uint *map [[buffer(10)]], device const float *cached [[buffer(11)]]
kernel void rms05(STATE, device const float *emb [[buffer(2)]],
                  device const float *norm [[buffer(3)]], HOT, LANE) {
    if(a.stop)return;
    if(p.layer==0 && map[a.ids[p.pos]]!=0xffffffffu){
        uint id=a.ids[p.pos];
        for(uint j=i;j<288;j+=64)a.x[j]=emb[id*288+j];
        for(uint j=i;j<864;j+=64)a.qkv[j]=cached[map[id]*864+j];
        return;
    }
    threadgroup float v[288], sums[16], inv[1];
    normalize02(a,p,emb,norm,i,2*p.layer,v,sums,inv);
}
kernel void qkv05(MATRIX,HOT){
    if(p.layer==0 && map[a.ids[p.pos]]!=0xffffffffu)return;
    START;
    threadgroup float buf[64];
    buf[i]=part02(w,d,a.z,base+row*9,9,lane);
    SYNC;
    if(lane==0)a.qkv[row]=fold02(buf+i);
}
// The last layer's earlier prompt positions need only K and V, never its output.
kernel void kv05(STATE,device const float2 *rot [[buffer(6)]],LANE,GROUP){
    if(a.stop)return;
    uint t=p.pos,h=g*48,start=p.layer*128*288+h+t*288;
    if(i<24){
        float2 r=rot[t*24+i];
        uint j=2*i,u=h+j;
        float x=a.qkv[288+u],y=a.qkv[289+u];
        a.key[start+j]=x*r.y-y*r.x;
        a.key[start+j+1]=x*r.x+y*r.y;
    }
    if(i<48)a.val[start+i]=a.qkv[576+h+i];
}
// CPU's signed base-254 three-digit representation is combined into a
// single fixed-point integer before projection. |q|<=127*64516, so even
// 32 products with magnitude 8 fit signed 32 bits (2,097,544,192).
inline int code05(float x,float peak){
    if(peak==0.0f)return 0;
    float z=x*(127.0f/peak);
    float h=rint(z),l=(z-h)*254.0f;
    float m=rint(l),t=rint((l-m)*254.0f);
    return clamp(int(h)*64516+int(m)*254+int(t),-8193532,8193532);
}
kernel void ffnorm05(STATE,device const float *norm [[buffer(3)]],LANE){
    if(a.stop)return;
    threadgroup float v[288],sums[16],inv[1];
    for(uint j=i;j<288;j+=64)v[j]=a.x[j];
    SYNC;
    if(i<16){
        float s=0;
        for(uint j=i;j<288;j+=16)s+=v[j]*v[j];
        sums[i]=s;
    }
    SYNC;
    if(i==0){
        float s=0;for(uint j=0;j<16;j++)s+=sums[j];
        inv[0]=1.0f/sqrt(s/288.0f+1e-5f);
    }
    SYNC;
    for(uint j=i;j<288;j+=64)v[j]=v[j]*inv[0]*norm[(2*p.layer+1)*288+j];
    SYNC;
    if(i<9){
        float peak=0;for(uint j=0;j<32;j++)peak=max(peak,abs(v[i*32+j]));
        sums[i]=peak;
        a.dscale[i]=(peak/127.0f)*(1.0f/64516.0f);
    }
    SYNC;
    for(uint j=i;j<288;j+=64)a.digits[j]=code05(v[j],sums[j/32]);
}
// Eight lanes share a gate row. A group finishes all 32 hidden coordinates
// of a block, quantizes the block once and hands it directly to down.
// Separate buffers prevent a producer from overwriting input digits that
// a different group has not read yet.
kernel void relay05(STATE,device const uchar *w [[buffer(4)]],
                    device const float *d [[buffer(5)]], LANE,GROUP){
    if(a.stop)return;
    uint lane=i%8,row=g*32+i/8,b0=p.layer*31104+10368+row*9;
    float s=0,u=0;
    for(uint j=0;j<9;j++){
        uint b=b0+j,ub=b+6912;
        int acc=0,acu=0;
        for(uint k=lane;k<16;k+=8){
            int x=a.digits[j*32+k],y=a.digits[j*32+16+k];
            uint c=w[b*16+k],v=w[ub*16+k];
            acc+=(int(c&15u)-8)*x+(int(c>>4)-8)*y;
            acu+=(int(v&15u)-8)*x+(int(v>>4)-8)*y;
        }
        s+=float(acc)*(d[b]*a.dscale[j]);
        u+=float(acu)*(d[ub]*a.dscale[j]);
    }
    threadgroup float gs[256],us[256],hidden[32],peak[1];
    gs[i]=s;us[i]=u;
    SYNC;
    if(lane==0){
        float gg=0,up=0;
        for(uint k=0;k<8;k++){gg+=gs[i+k];up+=us[i+k];}
        hidden[i/8]=(gg/(1.0f+exp(-gg)))*up;
    }
    SYNC;
    if(i==0){
        float top=0;for(uint j=0;j<32;j++)top=max(top,abs(hidden[j]));
        peak[0]=top;
        a.hscale[g]=(top/127.0f)*(1.0f/64516.0f);
    }
    SYNC;
    if(i<32)a.hidden[g*32+i]=code05(hidden[i],peak[0]);
}
kernel void consume05(STATE,device const uchar *w [[buffer(4)]],
                      device const float *d [[buffer(5)]], LANE,GROUP){
    if(a.stop)return;
    uint lane=i%16,row=g*4+i/16,b0=p.layer*31104+24192+row*24;
    float s=0;
    for(uint j=0;j<24;j++){
        uint b=b0+j,c=w[b*16+lane];
        int x=a.hidden[j*32+lane],y=a.hidden[j*32+16+lane];
        int sum=(int(c&15u)-8)*x+(int(c>>4)-8)*y;
        s+=float(sum)*(d[b]*a.hscale[j]);
    }
    threadgroup float buf[64];
    buf[i]=s;
    SYNC;
    if(lane==0)a.x[row]+=fold02(buf+i);
}

// GPU07: gate and up share the same input-coordinate pair. The two weight
// codes and scales are stored next to each other. Strict accumulation order
// is retained independently in both components.
#define PAIR_WEIGHTS device const uchar2 *pair [[buffer(12)]], device const float2 *factor [[buffer(13)]]
#define PAIRED_GATE(INPUT) \
    float2 sum = float2(0.0f); \
    uint off = p.layer*6912 + row*9; \
    for(uint j=0;j<9;j++){ \
        uint b=off+j; \
        uint2 code=uint2(pair[b*16+lane]); \
        float2 d=factor[b]; \
        float2 lo=d*float2(int2(code & uint2(15u))-int2(8)); \
        float2 hi=d*float2(int2(code >> uint2(4u))-int2(8)); \
        float x=INPUT[j*32+lane], y=INPUT[j*32+16+lane]; \
        sum+=lo*x; \
        sum+=hi*y; \
    } \
    threadgroup float gu[128]; \
    gu[i]=sum.x; gu[i+64]=sum.y; \
    SYNC; \
    if(lane==0){ \
        float gate=fold02(gu+i); \
        a.qkv[row]=(gate/(1.0f+exp(-gate)))*fold02(gu+i+64); \
    }

kernel void gate_pair07(STATE, PAIR_WEIGHTS, LANE, GROUP){
    START;
    PAIRED_GATE(a.z)
}

// Alternative: materialize a private normalized input field once per group.
// Removes the separate FFN norm dispatch, but replicates RMS work across
// groups. The arithmetic and 16-way reduction are identical to ffnorm02.
kernel void gate_norm07(STATE, device const float *norm [[buffer(3)]],
                        PAIR_WEIGHTS, LANE, GROUP){
    START;
    threadgroup float normed[288], sums[16], inv[1];
    for(uint j=i;j<288;j+=64) normed[j]=a.x[j];
    SYNC;
    if(i<16){
        float s=0;
        for(uint j=i;j<288;j+=16) s+=normed[j]*normed[j];
        sums[i]=s;
    }
    SYNC;
    if(i==0){
        float s=0;
        for(uint j=0;j<16;j++) s+=sums[j];
        inv[0]=1.0f/sqrt(s/288.0f+1e-5f);
    }
    SYNC;
    for(uint j=i;j<288;j+=64) normed[j]=normed[j]*inv[0]*norm[(2*p.layer+1)*288+j];
    SYNC;
    PAIRED_GATE(normed)
}
