#include <metal_stdlib>
using namespace metal;
struct Shape { uint blocks, rows; };
#define ARGS device const uchar *w [[buffer(0)]], device const float *d [[buffer(1)]], device const float *x [[buffer(2)]], device float *y [[buffer(3)]], device float *pal [[buffer(4)]], constant Shape &p [[buffer(5)]], uint i [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]
inline float fold(threadgroup const float *s){
    float r=0;
    for(uint j=0;j<16;j++) r+=s[j];
    return r;
}
kernel void direct04(ARGS){
    uint lane=i%16, row=g*4+i/16;
    float s=0;
    for(uint j=0;j<p.blocks;j++){
        uint b=row*p.blocks+j;
        uint c=w[b*16+lane];
        float lo=d[b]*float(int(c&15u)-8);
        float hi=d[b]*float(int(c>>4)-8);
        s+=lo*x[j*32+lane];
        s+=hi*x[j*32+16+lane];
    }
    threadgroup float buf[64]; buf[i]=s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(lane==0) y[row]=fold(buf+i);
}
kernel void pair04(ARGS){
    uint lane=i%16, row=g*4+i/16;
    float s=0;
    for(uint j=0;j<p.blocks;j++){
        uint b=row*p.blocks+j, c=w[b*16+lane];
        float a=x[j*32+lane], z=x[j*32+16+lane];
        s+=(float(int(c&15u)-8)*a+float(int(c>>4)-8)*z)*d[b];
    }
    threadgroup float buf[64]; buf[i]=s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(lane==0) y[row]=fold(buf+i);
}
kernel void prepare04(ARGS){
    uint j=g/16, lane=g%16;
    float a=x[j*32+lane], z=x[j*32+16+lane];
    for(uint c=i;c<256;c+=64)
        pal[g*256+c]=float(int(c&15u)-8)*a+float(int(c>>4)-8)*z;
}
kernel void lookup04(ARGS){
    uint lane=i%16, row=g*4+i/16;
    float s=0;
    for(uint j=0;j<p.blocks;j++){
        uint b=row*p.blocks+j, c=w[b*16+lane];
        s+=pal[(j*16+lane)*256+c]*d[b];
    }
    threadgroup float buf[64]; buf[i]=s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(lane==0) y[row]=fold(buf+i);
}
kernel void antipodal_prepare04(ARGS){
    uint j=g/16, lane=g%16;
    float a=x[j*32+lane], z=x[j*32+16+lane];
    for(uint c=i;c<128;c+=64)
        pal[g*128+c]=(float(c&15u)-7.5f)*a+(float(c>>4)-7.5f)*z;
}
kernel void antipodal04(ARGS){
    uint lane=i%16, row=g*4+i/16;
    float s=0;
    for(uint j=0;j<p.blocks;j++){
        uint b=row*p.blocks+j,c=w[b*16+lane];
        bool flip=c>=128;
        float v=pal[(j*16+lane)*128+(flip?255-c:c)];
        float a=x[j*32+lane], z=x[j*32+16+lane];
        s+=((flip?-v:v)-0.5f*(a+z))*d[b];
    }
    threadgroup float buf[64]; buf[i]=s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(lane==0) y[row]=fold(buf+i);
}
kernel void separable_prepare04(ARGS){
    uint j=g/16, lane=g%16;
    if(i<32){
        float x0=x[j*32+lane+(i/16)*16];
        pal[g*32+i]=float(int(i%16)-8)*x0;
    }
}
kernel void separable04(ARGS){
    uint lane=i%16,row=g*4+i/16;
    float s=0;
    for(uint j=0;j<p.blocks;j++){
        uint b=row*p.blocks+j,c=w[b*16+lane];
        uint k=(j*16+lane)*32;
        s+=(pal[k+(c&15u)]+pal[k+16+(c>>4)])*d[b];
    }
    threadgroup float buf[64]; buf[i]=s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(lane==0)y[row]=fold(buf+i);
}
