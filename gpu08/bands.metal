// Parallel retry. Compile the same moving coordinate system into five
// dispatches per layer. Normalization is local to a block of eight rows.
// mid08 is disjoint from the input, attention scratch and hidden vector.
#define PHASE08 device const uint *phase [[buffer(14)]]
inline uint idx08(uint i,uint shift){return (i+shift)%288;}
inline float part08(device const uchar *w,device const float *d,
                    threadgroup const float *v,uint off,uint lane){
    float s=0;
    for(uint j=0;j<9;j++){
        uint b=off+j,c=w[b*16+lane];
        s+=(d[b]*float(int(c&15u)-8))*v[j*32+lane];
        s+=(d[b]*float(int(c>>4)-8))*v[j*32+16+lane];
    }
    return s;
}
inline void band_norm08(threadgroup float *v,threadgroup float *sums,
                        device const float *norm,uint index,uint i){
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
        sums[16]=1.0f/sqrt(s/288.0f+1e-5f);
    }
    SYNC;
    for(uint j=i;j<288;j+=128) v[j]=v[j]*sums[16]*norm[index*288+j];
    SYNC;
}
kernel void qkv08(MATRIX, HOT, PHASE08, device const float *emb [[buffer(2)]],
                  device const float *norm [[buffer(3)]]){
    if(a.stop) return;
    uint l=p.layer, id=a.ids[p.pos], worker=g*128+i;
    if(l==0 && worker<288) a.x[idx08(worker,phase[0])]=emb[id*288+worker];
    if(l==0 && map[id]!=0xffffffffu){
        if(worker<864) a.qkv[worker]=cached[map[id]*864+worker];
        return;
    }
    threadgroup float v[288], sums[17], buf[128];
    for(uint j=i;j<288;j+=128) v[j]=l==0?emb[id*288+j]:a.x[idx08(j,phase[2*l])];
    band_norm08(v,sums,norm,2*l,i);
    uint lane=i%16,row=g*8+i/16;
    buf[i]=part08(w,d,v,l*31104+row*9,lane);
    SYNC;
    if(lane==0) a.qkv[row]=fold02(buf+i);
}
kernel void out08(MATRIX, PHASE08){
    START;
    threadgroup float tmp[64];
    tmp[i]=part02(w,d,a.z,base+7776+row*9,9,lane);
    SYNC;
    if(lane==0) a.mid08[idx08(row,phase[p.layer*2+1])]=a.x[idx08(row,phase[p.layer*2])]+fold02(tmp+i);
}
kernel void gate08(MATRIX, PHASE08, device const float *norm [[buffer(3)]]){
    if(a.stop) return;
    threadgroup float v[288], sums[17], buf[256];
    uint k=p.layer*2+1;
    for(uint j=i;j<288;j+=128) v[j]=a.mid08[idx08(j,phase[k])];
    band_norm08(v,sums,norm,k,i);
    uint lane=i%16,row=g*8+i/16,b=p.layer*31104+10368+row*9;
    buf[i]=part08(w,d,v,b,lane);
    buf[i+128]=part08(w,d,v,b+6912,lane);
    SYNC;
    if(lane==0){
        float u=fold02(buf+i);
        a.qkv[row]=(u/(1.0f+exp(-u)))*fold02(buf+i+128);
    }
}
kernel void down08(MATRIX, PHASE08){
    START;
    threadgroup float tmp[64];
    tmp[i]=part02(w,d,a.qkv,base+24192+row*24,24,lane);
    SYNC;
    if(lane==0) a.x[idx08(row,phase[p.layer*2+2])]=a.mid08[idx08(row,phase[p.layer*2+1])]+fold02(tmp+i);
}
