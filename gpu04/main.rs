#![allow(dead_code)]
#[path="../src/blocks.rs"] mod blocks;
#[path="../src/gguf.rs"] mod gguf;
use metal::*;
use objc::{msg_send,sel,sel_impl};
use std::{path::Path,time::Instant,fmt::Write as _};
fn split<F: Fn(usize,&mut [f32])+Sync>(out:&mut [f32],f:F){ f(0,out); }
mod model {
    include!("../native/tt04/baseline/model.rs");
    fn project_mode<const M:usize,const N:usize>(w:&Matrix,x:&[f32])->[f32;N]{mul(w,x)}
    include!("../native/tt04/src/fused.rs");
    impl Fused<'_>{
        pub fn capture(&self, token:usize,kv:&mut Cache, mut emit:impl FnMut(usize,&[f32],&[f32])){
            self.0.fused::<2>(token,kv,0,None,|l,n,_,gate,_|emit(l,n,gate));
        }
    }
}
const LABELS:[&str;5]=["GPU02-direct","Pair-direct","Palette256","Antipodal128","Separable32"];
const NAMES:[&str;8]=["direct04","pair04","prepare04","lookup04","antipodal_prepare04","antipodal04","separable_prepare04","separable04"];
struct Weights{w:Buffer,d:Buffer,raw:Vec<u8>,scales:Vec<f32>,n:usize,r:usize}
struct Case<'a>{w:&'a Weights,x:Buffer,pal:Buffer,y:[Buffer;5],gold:Vec<f64>}
fn upload<T:Copy>(d:&DeviceRef,v:&[T])->Buffer{
    d.new_buffer_with_data(v.as_ptr().cast(),std::mem::size_of_val(v) as u64,MTLResourceOptions::StorageModeShared)
}
fn alloc(d:&DeviceRef,n:usize)->Buffer{d.new_buffer(n as u64,MTLResourceOptions::StorageModeShared)}
fn weights(d:&DeviceRef,m:&gguf::Model,l:usize,down:bool)->Weights{
    let names=if down{vec!["ffn_down"]}else{vec!["ffn_gate","ffn_up"]};
    let (n,r)=if down{(24,288)}else{(9,1536)};
    let mut raw=vec![]; let mut scales=vec![];
    for name in names{
        let t=m.get(&format!("blk.{l}.{name}.weight")).unwrap();
        assert_eq!((t.kind,t.width),(2,n*32));
        for b in t.data(m).chunks_exact(18){
            raw.extend_from_slice(&b[2..]); scales.push(model::scale(b));
        }
    }
    assert_eq!(raw.len(),r*n*16);
    Weights{w:upload(d,&raw),d:upload(d,&scales),raw,scales,n,r}
}
fn case<'a>(d:&DeviceRef,w:&'a Weights,x:&[f32])->Case<'a>{
    assert_eq!(x.len(),w.n*32);
    let gold=(0..w.r).map(|r|{
        let mut sum=0f64;
        for b in 0..w.n{
            for i in 0..16{
                let k=r*w.n+b; let c=w.raw[k*16+i];
                sum+=w.scales[k] as f64*((c as i32&15)-8) as f64*x[b*32+i] as f64;
                sum+=w.scales[k] as f64*((c as i32>>4)-8) as f64*x[b*32+16+i] as f64;
            }
        }
        sum
    }).collect();
    Case{w,x:upload(d,x),pal:alloc(d,w.n*16*256*4),y:std::array::from_fn(|_|alloc(d,w.r*4)),gold}
}
fn run(q:&CommandQueueRef,pipes:&[ComputePipelineState],cases:&[Case],mode:usize,reverse:bool)->(f64,f64){
    objc::rc::autoreleasepool(||{
        let start=Instant::now();
        let cb=q.new_command_buffer();
        let enc=cb.new_compute_command_encoder();
        for k in 0..cases.len(){
            let c=&cases[if reverse{cases.len()-1-k}else{k}]; let w=c.w;
            for (i,b) in [&w.w,&w.d,&c.x,&c.y[mode],&c.pal].into_iter().enumerate(){enc.set_buffer(i as u64,Some(b),0);}
            let shape=[w.n as u32,w.r as u32]; enc.set_bytes(5,8,shape.as_ptr().cast());
            let dispatch=|p:usize,g:usize|{
                enc.set_compute_pipeline_state(&pipes[p]);
                enc.dispatch_thread_groups(MTLSize::new(g as u64,1,1),MTLSize::new(64,1,1));
            };
            match mode{
                0=>dispatch(0,w.r/4),
                1=>dispatch(1,w.r/4),
                2=>{dispatch(2,w.n*16); enc.memory_barrier_with_resources(&[&c.pal]); dispatch(3,w.r/4);}
                3=>{dispatch(4,w.n*16); enc.memory_barrier_with_resources(&[&c.pal]); dispatch(5,w.r/4);}
                4=>{dispatch(6,w.n*16); enc.memory_barrier_with_resources(&[&c.pal]); dispatch(7,w.r/4);}
                _=>unreachable!()
            }
        }
        enc.end_encoding(); cb.commit(); cb.wait_until_completed();
        let wall=start.elapsed().as_secs_f64()*1e6;
        assert_eq!(cb.status(),MTLCommandBufferStatus::Completed);
        let a:f64=unsafe{msg_send![cb,GPUStartTime]};
        let b:f64=unsafe{msg_send![cb,GPUEndTime]};
        assert!(a>0. && b>a,"missing device timestamps");
        ((b-a)*1e6,wall)
    })
}
fn audit(cases:&[Case],mode:usize)->(f64,usize,usize){
    let mut max=0f64; let mut bad=0; let mut count=0;
    for c in cases{
        let y=unsafe{std::slice::from_raw_parts(c.y[mode].contents().cast::<f32>(),c.w.r)};
        for (&v,&g) in y.iter().zip(&c.gold){
            let diff=(v as f64-g).abs(); max=max.max(diff);
            bad+=usize::from(!v.is_finite()||diff>1e-4+2e-5*g.abs()); count+=1;
        }
    }
    (max,bad,count)
}
fn main(){
    let args:Vec<_>=std::env::args().collect(); assert_eq!(args.len(),3);
    let m=gguf::Model::open(Path::new(&args[1])).unwrap();
    let net=model::Fused::new(&m);
    let d=Device::system_default().expect("Metal unavailable");
    let opt=CompileOptions::new(); opt.set_fast_math_enabled(false);
    let lib=d.new_library_with_source(include_str!("palette.metal"),&opt).unwrap();
    let pipes:Vec<_>=NAMES.iter().map(|n|{
        let p=d.new_compute_pipeline_state_with_function(&lib.get_function(n,None).unwrap()).unwrap();
        assert!(p.max_total_threads_per_threadgroup()>=64); p
    }).collect();
    println!("GPU04 | {} | strict math | FFN operators only",d.name());
    let q=d.new_command_queue();
    let banks:Vec<_>=(0..6).map(|l|[weights(&d,&m,l,false),weights(&d,&m,l,true)]).collect();
    let raw=std::fs::read(&args[1]).unwrap(); let vocab=model::vocab(&raw);
    let tok=|s:&str| vocab.iter().position(|&v|v==s).unwrap_or_else(||panic!("missing token {s}"));
    let mut sets:[Vec<Case>;2]=Default::default();
    for seq in [["▁The","▁sun"],["▁One","▁day"]]{
        let mut kv=model::Cache::new();
        net.capture(1,&mut kv,|_,_,_|{});
        net.capture(tok(seq[0]),&mut kv,|_,_,_|{});
        net.capture(tok(seq[1]),&mut kv,|l,n,h|{
            sets[0].push(case(&d,&banks[l][0],n));sets[1].push(case(&d,&banks[l][1],h));
        });
    }
    let mut report=String::from("family\tmethod\tpass\tdevice_us\twall_us\tmax_abs\tbad\tcount\n");
    let mut control=0.; let mut best_sum=0.;
    for (f,cases) in sets.iter().enumerate(){
        let family=["gate+up","down"][f]; assert_eq!(cases.len(),12);
        for mode in 0..5{run(&q,&pipes,cases,mode,false);}
        let mut times=[[0.;2];5]; let mut walls=[[0.;2];5]; let mut good=[false;5];
        for pass in 0..2{
            for k in 0..5{
                let mode=if pass==0{k}else{4-k};
                let (dev,wall)=run(&q,&pipes,cases,mode,pass==1);
                let (err,bad,count)=audit(cases,mode);
                good[mode]=if pass==0{bad==0}else{good[mode]&&bad==0};
                times[mode][pass]=dev; walls[mode][pass]=wall;
                writeln!(report,"{family}\t{}\t{}\t{dev:.3}\t{wall:.3}\t{err:.8e}\t{bad}\t{count}",LABELS[mode],pass+1).unwrap();
            }
        }
        assert!(good[0],"GPU02 direct check failed");
        let mut win=0;
        for i in 0..5{
            let sum=times[i].iter().sum::<f64>();
            println!("{family:8} {:13} {:8.2} us/projection | device {:.3}x | wall {:.3}x | {}",LABELS[i],sum/24.,times[0].iter().sum::<f64>()/sum,walls[0].iter().sum::<f64>()/walls[i].iter().sum::<f64>(),if good[i]{"PASS"}else{"FAIL"});
            if i>0&&good[i]&&(0..2).all(|p|times[i][p]*1.10<times[0][p]&&walls[i][p]<walls[0][p])&&sum<times[win].iter().sum::<f64>(){win=i;}
        }
        println!("{family} selected: {}",LABELS[win]);
        control+=times[0].iter().sum::<f64>();best_sum+=times[win].iter().sum::<f64>();
    }
    std::fs::write(Path::new(&args[2]).join("operators.tsv"),report).unwrap();
    println!("FFN projection-only selected speedup {:.3}x | {} | no inference/backend change",control/best_sum,if control/best_sum>=1.5{"ADVANCE"}else{"STOP"});
}
