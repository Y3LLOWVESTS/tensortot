// One threadgroup owns a whole causal position. The 12 boundary shifts come
// from fixed-v1. Alternate rings prevent overwriting a coordinate still read
// by another lane. Older KV positions are read-only for this dispatch.
inline uint slot08(uint j, uint shift) {
    uint k=j+shift;
    return k<288 ? k : k-288;
}

inline void normalize08(threadgroup const float *x, uint shift,
                        device const float *norm, uint idx,
                        threadgroup float *z, threadgroup float *scratch, uint i) {
    if(i<16){
        float s=0.0f;
        for(uint j=i;j<288;j+=16){
            float v=x[slot08(j,shift)];
            s+=v*v;
        }
        scratch[i]=s;
    }
    SYNC;
    if(i==0){
        float s=0.0f;
        for(uint j=0;j<16;j++) s+=scratch[j];
        scratch[16]=1.0f/sqrt(s/288.0f+1e-5f);
    }
    SYNC;
    for(uint j=i;j<288;j+=WIDTH08)
        z[j]=x[slot08(j,shift)]*scratch[16]*norm[idx*288+j];
    SYNC;
}

// Planes of four paired bytes per row, then all rows, within each block.
// Keep 16 separate partial sums. Fold in original order.
inline float dot08(device const uchar4 *codes, device const float *scales,
                   uint first, uint rows, uint blocks, uint row,
                   threadgroup const float *x) {
    float4 s[4]={float4(0),float4(0),float4(0),float4(0)};
    for(uint b=0;b<blocks;b++){
        uint base=first+b*rows;
        float d=scales[base+row];
        for(uint g=0;g<4;g++){
            uint4 c=uint4(codes[4*base+g*rows+row]);
            uint f=b*32+g*4;
            float4 lo=d*float4(int4(c&uint4(15u))-int4(8));
            float4 hi=d*float4(int4(c>>uint4(4u))-int4(8));
            s[g]+=lo*float4(x[f],x[f+1],x[f+2],x[f+3]);
            s[g]+=hi*float4(x[f+16],x[f+17],x[f+18],x[f+19]);
        }
    }
    float y=0.0f;
    for(uint g=0;g<4;g++){
        y+=s[g].x; y+=s[g].y; y+=s[g].z; y+=s[g].w;
    }
    return y;
}

kernel void orbit08(STATE, device const float *emb [[buffer(2)]],
    device const float *norm [[buffer(3)]], device const float2 *rot [[buffer(6)]],
    HOT, device const uint *phase [[buffer(14)]],
    device const uchar4 *codes [[buffer(15)]], device const float *scales [[buffer(16)]], LANE) {
    if(a.stop) return;
    threadgroup float x[288], mid[288], z[288], qkv[864], scores[768], scratch[17];
    uint t=p.pos, id=a.ids[t];
    for(uint j=i;j<288;j+=WIDTH08) x[slot08(j,phase[0])]=emb[id*288+j];
    SYNC;
    for(uint l=0;l<6;l++){
        uint base=l*31104;
        if(l==0 && map[id]!=0xffffffffu){
            for(uint j=i;j<864;j+=WIDTH08) qkv[j]=cached[map[id]*864+j];
        } else {
            normalize08(x,phase[2*l],norm,2*l,z,scratch,i);
            for(uint j=i;j<864;j+=WIDTH08) qkv[j]=dot08(codes,scales,base,864,9,j,z);
        }
        SYNC;
        uint stateBase=l*128*288;
        for(uint j=i;j<144;j+=WIDTH08){
            uint u=2*j;
            float2 r=rot[t*24+(j%24)];
            float q0=qkv[u], q1=qkv[u+1], k0=qkv[288+u], k1=qkv[289+u];
            qkv[u]=q0*r.y-q1*r.x; qkv[u+1]=q0*r.x+q1*r.y;
            float kx=k0*r.y-k1*r.x, ky=k0*r.x+k1*r.y;
            qkv[288+u]=kx; qkv[289+u]=ky;
            uint at=stateBase+t*288+u;
            a.key[at]=kx; a.key[at+1]=ky;
            a.val[at]=qkv[576+u]; a.val[at+1]=qkv[577+u];
        }
        SYNC;
        if(l==5 && p.layer==0) return;
        for(uint r=i;r<6*(t+1);r+=WIDTH08){
            uint h=r/(t+1), pos=r%(t+1), j=h*48;
            float value=0;
            for(uint lane=0;lane<16;lane++){
                float s=0;
                for(uint f=lane;f<48;f+=16)
                    s+=qkv[j+f]*(pos==t?qkv[288+j+f]:a.key[stateBase+pos*288+j+f]);
                value+=s;
            }
            scores[128*h+pos]=value/sqrt(48.0f);
        }
        SYNC;
        if(i<6){
            float peak=scores[128*i];
            for(uint j=1;j<=t;j++) peak=max(peak,scores[128*i+j]);
            scratch[i]=peak;
        }
        SYNC;
        for(uint r=i;r<6*(t+1);r+=WIDTH08){
            uint h=r/(t+1), idx=128*h+(r%(t+1));
            scores[idx]=exp(scores[idx]-scratch[h]);
        }
        SYNC;
        if(i<6){
            float sum=0;
            for(uint j=0;j<=t;j++) sum+=scores[128*i+j];
            scratch[i]=sum;
        }
        SYNC;
        for(uint r=i;r<6*(t+1);r+=WIDTH08){
            uint h=r/(t+1);
            scores[128*h+(r%(t+1))]/=scratch[h];
        }
        SYNC;
        for(uint j=i;j<288;j+=WIDTH08){
            uint s=128*(j/48);
            float v=0;
            for(uint k=0;k<t;k++) v+=scores[s+k]*a.val[stateBase+k*288+j];
            z[j]=v+scores[s+t]*qkv[576+j];
        }
        SYNC;
        for(uint j=i;j<288;j+=WIDTH08)
            mid[slot08(j,phase[2*l+1])]=x[slot08(j,phase[2*l])]+dot08(codes,scales,base+7776,288,9,j,z);
        SYNC;
        normalize08(mid,phase[2*l+1],norm,2*l+1,z,scratch,i);
        for(uint j=i;j<768;j+=WIDTH08){
            float g=dot08(codes,scales,base+10368,768,9,j,z);
            float u=dot08(codes,scales,base+17280,768,9,j,z);
            qkv[j]=(g/(1.0f+exp(-g)))*u;
        }
        SYNC;
        for(uint j=i;j<288;j+=WIDTH08)
            x[slot08(j,phase[2*l+2])]=mid[slot08(j,phase[2*l+1])]+dot08(codes,scales,base+24192,288,24,j,qkv);
        SYNC;
    }
    for(uint j=i;j<288;j+=WIDTH08) a.x[j]=x[slot08(j,phase[12])];
}
