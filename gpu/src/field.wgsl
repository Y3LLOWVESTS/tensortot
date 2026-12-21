@group(0) @binding(0) var<storage,read> w:array<u32>;
@group(0) @binding(1) var<storage,read_write> s:array<u32>;
var<workgroup> peaks:array<f32,32>;
fn quant(i:u32,off:u32,b:u32){
 let k=i%32u;
 let x=bitcast<f32>(s[off+i]);
 peaks[k]=abs(x);
 workgroupBarrier();
 for(var j=16u;j>0u;j=j>>1u){
 if(k<j){peaks[k]=max(peaks[k],peaks[k+j]);}
 workgroupBarrier();
 }
 let peak=peaks[0];
 var z=0.0;
 if(peak>0.0){z=x*(127.0/peak);}
 let h=round(z);
 let v=(z-h)*254.0;
 let l=round(v);
 let t=round((v-l)*254.0);
 s[1632u+b+i]=(u32(i32(h))&255u)|((u32(i32(l))&255u)<<8u)|((u32(i32(t))&255u)<<16u);
 if(k==0u){s[2688u+(b+i)/32u]=bitcast<u32>(peak/127.0);}
}
fn dotblock(a:u32,b:u32,stride:u32)->vec3<i32>{
 var d=vec3<i32>(0);
 for(var j=0u;j<32u;j++){
 let raw=w[a+((j%16u)/4u)*stride];
 let q=i32((raw>>((j%4u)*8u+(j/16u)*4u))&15u)-8;
 let z=s[1632u+b*32u+j];
 let v=vec3<i32>(i32(z<<24u)>>24u,i32(z<<16u)>>24u,i32(z<<8u)>>24u);
 d+=v*q;
 }
 return d;
}
fn project(r:u32,down:bool)->f32{
 let n=select(9u,24u,down);
 let base=select(0u,13824u,down);
 let b=select(0u,9u,down);
 let x=select(0u,576u,down);
 var y=0.0;
 for(var j=0u;j<n;j++){
 let idx=base+r*n+j;
 if(MODE==0u){
 for(var k=0u;k<32u;k++){y+=bitcast<f32>(w[idx*32u+k])*bitcast<f32>(s[x+j*32u+k]);}
 }else{
 let stride=select(1u,32u,MODE==2u);
 let a=select(idx*5u,(base+(r/32u)*32u*n+j*32u)*5u+r%32u,MODE==2u);
 let d=dotblock(a,b+j,stride);
 let val=f32(d.x)+f32(d.y)*(1.0/254.0)+f32(d.z)*(1.0/64516.0);
 y+=val*(bitcast<f32>(w[a+4u*stride])*bitcast<f32>(s[2688u+b+j]));
 }
 }
 return y;
}
@compute @workgroup_size(32) fn prep(@builtin(global_invocation_id) p:vec3<u32>){quant(p.x,0u,0u);}
@compute @workgroup_size(32) fn gateup(@builtin(global_invocation_id) p:vec3<u32>){
 let g=project(p.x,false);
 let u=project(p.x+768u,false);
 s[576u+p.x]=bitcast<u32>((g/(1.0+exp(-g)))*u);
}
@compute @workgroup_size(32) fn repack(@builtin(global_invocation_id) p:vec3<u32>){quant(p.x,576u,288u);}
@compute @workgroup_size(32) fn outputrow(@builtin(global_invocation_id) p:vec3<u32>){
 s[1344u+p.x]=bitcast<u32>(bitcast<f32>(s[288u+p.x])+project(p.x,true));
}
@compute @workgroup_size(32) fn audit(@builtin(global_invocation_id) p:vec3<u32>){
 let idx=p.x;
 let down=idx>=13824u;
 let base=select(0u,13824u,down);
 let n=select(9u,24u,down);
 let r=(idx-base)/n;
 let j=(idx-base)%n;
 let stride=select(1u,32u,MODE==2u);
 let a=select(idx*5u,(base+(r/32u)*32u*n+j*32u)*5u+r%32u,MODE==2u);
 let d=dotblock(a,select(0u,9u,down)+j,stride);
 for(var k=0u;k<3u;k++){s[2721u+3u*idx+k]=u32(d[k]);}
}
