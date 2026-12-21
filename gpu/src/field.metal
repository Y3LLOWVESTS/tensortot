#include <metal_stdlib>
using namespace metal;
#define ARGS device const uint *w [[buffer(0)]],device uint *s [[buffer(1)]],uint i [[thread_position_in_grid]]
inline void encodeDigits(device uint* s,uint i,uint x0,uint b,threadgroup float *p){
 uint k=i%32;
 float x=as_type<float>(s[x0+i]);
 p[k]=abs(x);
 threadgroup_barrier(mem_flags::mem_threadgroup);
 for(uint j=16;j;j>>=1){
 if(k<j)p[k]=max(p[k],p[k+j]);
 threadgroup_barrier(mem_flags::mem_threadgroup);
 }
 float peak=p[0],z=peak>0?x*(127.0f/peak):0.0f;
 float h=rint(z),v=(z-h)*254.0f,l=rint(v),t=rint((v-l)*254.0f);
 s[1632+b+i]=(uint(int(h))&255)|((uint(int(l))&255)<<8)|((uint(int(t))&255)<<16);
 if(k==0)s[2688+(b+i)/32]=as_type<uint>(peak/127.0f);
}
inline int3 product(device const uint *w,device uint *s,uint a,uint b){
 int3 d=0;
 for(uint k=0;k<4;k++){
 uint raw=w[a+k*(MODE==2?32:1)];
 for(uint j=0;j<4;j++){
 uint z=raw>>(8*j);
 char4 l=as_type<char4>(s[1632+b*32+4*k+j]);
 char4 h=as_type<char4>(s[1648+b*32+4*k+j]);
 d+=int3(l.xyz)*(int(z&15)-8)+int3(h.xyz)*(int((z>>4)&15)-8);
 }}
 return d;
}
inline uint addressOf(uint base,uint r,uint n,uint j){
 return MODE==2?(base+(r/32)*32*n+j*32)*5+r%32:(base+r*n+j)*5;
}
inline float project(device const uint*w,device uint*s,uint r,bool down){
 uint n=down?24:9,base=down?13824:0,b=down?9:0;
 float y=0;
 for(uint j=0;j<n;j++){
 if(MODE==0){
 for(uint k=0;k<32;k++)y+=as_type<float>(w[(base+r*n+j)*32+k])*as_type<float>(s[(down?576:0)+j*32+k]);
 }else{
 uint a=addressOf(base,r,n,j);
 int3 d=product(w,s,a,b+j);
 float v=float(d.x)+float(d.y)*(1.0f/254.0f)+float(d.z)*(1.0f/64516.0f);
 y+=v*(as_type<float>(w[a+(MODE==2?128:4)])*as_type<float>(s[2688+b+j]));
 }}
 return y;
}
kernel void prep(ARGS){threadgroup float p[32];encodeDigits(s,i,0,0,p);}
kernel void gateup(ARGS){
 float g=project(w,s,i,false),u=project(w,s,i+768,false);
 s[576+i]=as_type<uint>((g/(1.0f+exp(-g)))*u);
}
kernel void repack(ARGS){threadgroup float p[32];encodeDigits(s,i,576,288,p);}
kernel void outputrow(ARGS){s[1344+i]=as_type<uint>(as_type<float>(s[288+i])+project(w,s,i,true));}
kernel void audit(ARGS){
 bool down=i>=13824;
 uint base=down?13824:0,n=down?24:9,j=(i-base)%n;
 int3 d=product(w,s,addressOf(base,(i-base)/n,n,j),(down?9:0)+j);
 for(uint k=0;k<3;k++)s[2721+3*i+k]=uint(d[k]);
}
