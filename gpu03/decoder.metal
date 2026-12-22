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
    float floor03,az03,xn03;
    uint touched03[471],total03;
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
    threadgroup uint rows[64],counts[64];
    uint count=0;
    uint best=i;
    bool good=true;
    for(uint j=i;j<471;j+=64){
        good=good && a.row[j]<15072;
#if BOUND
        count+=a.touched03[j];
#endif
        if(a.high[j]>a.high[best]) best=j;
    }
    vals[i]=a.high[best];
    rows[i]=good ? a.row[best] : 15072u;
    counts[i]=count;
    SYNC;
    if(i==0){
        best=0;
        for(uint j=0;j<64;j++){
            if(rows[j]>=15072){ a.fault=1; a.stop=1; return; }
            if(vals[j]>vals[best] || (vals[j]==vals[best] && rows[j]<rows[best])) best=j;
        }
        
#if BOUND
        for(uint j=0;j<64;j++)a.total03+=counts[j];
#endif
        uint id=first[rows[best]];
        a.ids[p.pos+1]=id;
        a.count+=1;
        if(id==2) a.stop=1;
    }
}

// Each SIMD lane owns one output row; 32 adjacent rows share the input.
// One activation factor and one scale multiplication per 32 coefficients.
inline float4 read4_03(device const float *x,uint j){
    return float4(x[j*4],x[j*4+1],x[j*4+2],x[j*4+3]);
}
inline void input03(device const float *x, device const float *norm,
                    threadgroup float4 *v,threadgroup float *scratch,uint i){
    float sum=0;
    for(uint j=i;j<288;j+=32) sum+=x[j]*x[j];
    scratch[i]=sum;
    SYNC;
    for(uint stride=16;stride>0;stride>>=1){
        if(i<stride)scratch[i]+=scratch[i+stride];
        SYNC;
    }
    float inv=1.0f/sqrt(scratch[0]/288.0f+1e-5f);
    for(uint j=i;j<72;j+=32) v[j]=read4_03(x,j)*inv*read4_03(norm,j);
}
inline float row03(device const uint *w,device const float *d,
                   threadgroup const float4 *v,uint b,uint n,uint i){
    float result=0;
    for(uint j=0;j<n;j++){
        uint tile=b+j*32;
        float s=0;
        for(uint k=0;k<4;k++){
            uint p=w[tile*4+k*32+i];
            uint4 q=uint4(p,p>>8,p>>16,p>>24)&255u;
            float4 lo=float4(int4(q&15u)-8);
            float4 hi=float4(int4(q>>4)-8);
            s+=dot(lo,v[j*8+k])+dot(hi,v[j*8+k+4]);
        }
        result+=s*d[tile+i];
    }
    return result;
}
#define TILED STATE, device const uint *w [[buffer(10)]], device const float *d [[buffer(11)]], LANE,GROUP
kernel void qkv03(TILED,device const float *emb [[buffer(2)]],
                  device const float *norm [[buffer(3)]]){
    if(a.stop)return;
    threadgroup float4 v[72];
    device const float *x=p.layer==0 ? emb+a.ids[p.pos]*288 : a.x;
    threadgroup float scratch[32];
    input03(x,norm+p.layer*576,v,scratch,i);
    SYNC;
    a.qkv[g*32+i]=row03(w,d,v,p.layer*31104+g*288,9,i);
}
kernel void out03(TILED,device const float *emb [[buffer(2)]]){
    if(a.stop)return;
    threadgroup float4 v[72];
    for(uint j=i;j<72;j+=32) v[j]=read4_03(a.z,j);
    SYNC;
    uint r=g*32+i;
    float x=p.layer==0 ? emb[a.ids[p.pos]*288+r] : a.x[r];
    a.x[r]=x+row03(w,d,v,p.layer*31104+7776+g*288,9,i);
}
kernel void gate03(TILED,device const float *norm [[buffer(3)]]){
    if(a.stop)return;
    threadgroup float4 v[72];
    threadgroup float scratch[32];
    input03(a.x,norm+p.layer*576+288,v,scratch,i);
    SYNC;
    uint b=p.layer*31104+10368+g*288;
    float u=row03(w,d,v,b,9,i);
    a.qkv[g*32+i]=(u/(1.0f+exp(-u)))*row03(w,d,v,b+6912,9,i);
}
kernel void down03(TILED){
    if(a.stop)return;
    threadgroup float4 v[192];
    for(uint j=i;j<192;j+=32) v[j]=read4_03(a.qkv,j);
    SYNC;
    a.x[g*32+i]+=row03(w,d,v,p.layer*31104+24192+g*768,24,i);
}

// Exact Q8 score in block order. All comparisons use original row indices.
inline float score03(device Arena &a,device const char4 *codes,device const float *d,uint r){
    float s=0;
    for(uint b=0;b<9;b++){
        int4 acc=int4(0);
        for(uint j=0;j<8;j++){
            uint m=b*8+j,u=m*4;
            int4 x=int4(a.qx[u],a.qx[u+1],a.qx[u+2],a.qx[u+3]);
            acc+=int4(codes[m*15072+r])*x;
        }
        s+=float(acc.x+acc.y+acc.z+acc.w)*(d[b*15072+r]*a.scale[b]);
    }
    return s;
}
kernel void seed03(STATE,device const char4 *codes [[buffer(7)]],
                   device const float *d [[buffer(8)]],device const float *meta [[buffer(12)]],
                   LANE,GROUP){
    if(a.stop)return;
    uint r=as_type<uint>(meta[288+2*15072+g*32+i]);
    float s=score03(a,codes,d,r);
    threadgroup float scratch[32];
    scratch[i]=s;
    SYNC;
    for(uint stride=16;stride>0;stride>>=1){
        if(i<stride)scratch[i]=max(scratch[i],scratch[i+stride]);
        SYNC;
    }
    if(i==0)a.high[g]=scratch[0];
}
kernel void floor03(STATE,device const float *meta [[buffer(12)]],LANE){
    if(a.stop)return;
    float z=0,sq=0;
    for(uint j=i;j<288;j+=32){
        float x=float(a.qx[j])*a.scale[j/32];
        z+=meta[j]*x;
        sq+=x*x;
    }
    threadgroup float2 scratch[32];
    scratch[i]=float2(z,sq);
    SYNC;
    for(uint stride=16;stride>0;stride>>=1){
        if(i<stride)scratch[i]+=scratch[i+stride];
        SYNC;
    }
    float az=scratch[0].x,xn=sqrt(scratch[0].y);
    if(i==0){
        float floor=a.high[0];
        for(uint j=1;j<8;j++)floor=max(floor,a.high[j]);
        a.floor03=floor;a.az03=az;a.xn03=xn;
    }
}
kernel void bound03(STATE,device const char4 *codes [[buffer(7)]],
                    device const float *d [[buffer(8)]],device const float *meta [[buffer(12)]],
                    LANE,GROUP){
    if(a.stop)return;
    uint r=g*32+i;
    float norm=a.xn03;
    float upper=meta[288+r]*a.az03+meta[288+15072+r]*norm+4e-5f*(1.0f+norm);
    bool keep=!(upper<a.floor03);
    float s=keep?score03(a,codes,d,r):-3.402823466e+38f;
    threadgroup float vals[32];
    vals[i]=s;
    threadgroup uint counts[32];
    counts[i]=uint(keep);
    SYNC;
    for(uint stride=16;stride>0;stride>>=1){
        if(i<stride)counts[i]+=counts[i+stride];
        SYNC;
    }
    uint evaluated=counts[0];
    if(i==0){
        uint best=0;bool good=true;
        for(uint j=0;j<32;j++){good=good&&isfinite(vals[j]);if(vals[j]>vals[best])best=j;}
        a.high[g]=vals[best];a.row[g]=good?g*32+best:15072u;
        a.touched03[g]=evaluated;
    }
}
