use std::{arch::x86_64::*, env, fs::File, io::{Read, Seek, SeekFrom}, os::fd::AsRawFd, path::Path, sync::mpsc::sync_channel, thread, time::Instant};

const BLOCK: usize = 144;
const TILE: usize = 16 * 1024 * 1024;
const POS: usize = 8;
const WORKERS: usize = 4;

unsafe extern "C" { fn fcntl(fd: i32, cmd: i32, ...) -> i32; }

struct Matrix { name: String, width: usize, rows: usize, offset: u64 }
struct Input { q: Vec<i8>, sums: Vec<i32> }

fn matrices(path: &Path, full: bool, size: u64) -> Vec<Matrix> {
    let manifest = std::fs::read_to_string(path).unwrap();
    let mut result = Vec::new();
    for line in manifest.lines().skip(1) {
        let p: Vec<_> = line.split('\t').collect();
        if p[1] != "Q4_K" || !p[0].contains(".ffn_") || (!full && !p[0].starts_with("blk.0.")) { continue; }
        let dims: Vec<usize> = p[2].split('x').map(|x| x.parse().unwrap()).collect();
        assert_eq!(dims.len(), 2);
        let (width, rows) = (dims[0], dims[1]);
        assert_eq!(width % 256, 0);
        let offset: u64 = p[3].parse().unwrap();
        let bytes = width / 256 * BLOCK * rows;
        assert_eq!(bytes, p[4].parse::<usize>().unwrap());
        assert!(offset.checked_add(bytes as u64).unwrap() <= size);
        result.push(Matrix { name: p[0].into(), width, rows, offset });
    }
    assert_eq!(result.len(), if full {156} else {3});
    result
}

fn inputs(width: usize) -> [Input; POS] {
    let mut state = 0x7245_8812_1903_531au64;
    std::array::from_fn(|_| {
        let q: Vec<i8> = (0..width).map(|_| {
            state ^= state << 13; state ^= state >> 7; state ^= state << 17;
            ((state % 255) as i16 - 127) as i8
        }).collect();
        let sums = q.chunks_exact(32).map(|g| g.iter().map(|&x| x as i32).sum()).collect();
        Input { q, sums }
    })
}

fn scale_min(s: &[u8], j: usize) -> (i32, i32) {
    if j < 4 { ((s[j] & 63) as i32, (s[j+4] & 63) as i32) }
    else { (((s[j+4]&15)|((s[j-4]>>6)<<4)) as i32, ((s[j+4]>>4)|((s[j]>>6)<<4)) as i32) }
}

fn half(h: u16) -> f64 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = (h >> 10) & 31;
    let m = h & 1023;
    assert_ne!(e,31,"nonfinite Q4_K scale");
    if e == 0 { sign * (m as f64) * 2f64.powi(-24) }
    else { sign * (1024+m as u32) as f64 * 2f64.powi(e as i32-25) }
}

fn reference(row: &[u8], input: &Input) -> (f64, f64) {
    let mut sum = 0.0; let mut abs = 0.0;
    for (i,b) in row.chunks_exact(BLOCK).enumerate() {
        let d = half(u16::from_le_bytes([b[0],b[1]]));
        let m = half(u16::from_le_bytes([b[2],b[3]]));
        for k in 0..256 {
            let g = k / 32;
            let (s,z) = scale_min(&b[4..16],g);
            let packed = b[16+(g/2)*32+k%32];
            let code = if g%2==0 {packed&15} else {packed>>4};
            let term = (d*s as f64*code as f64-m*z as f64)*input.q[i*256+k] as f64;
            sum += term; abs += term.abs();
        }
    }
    (sum,abs)
}

#[inline(always)]
unsafe fn horizontal(v: __m256i) -> i32 {
    let t = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    let t = _mm_hadd_epi32(t,t);
    _mm_cvtsi128_si32(_mm_hadd_epi32(t,t))
}

// TT40's unsigned nibble × signed activation arithmetic, extended to Q4_K.
// GPU09/GPU10's independent column accumulators share each packed load.
#[target_feature(enable="avx2,f16c")]
unsafe fn project<const N: usize>(row: &[u8], inputs: &[Input]) -> [f32; N] {
    let mut totals = [0f32; N];
    let mask = _mm256_set1_epi8(15);
    let ones = _mm256_set1_epi16(1);
    for (i,b) in row.chunks_exact(BLOCK).enumerate() {
        let bits = i32::from_le_bytes(b[..4].try_into().unwrap());
        let dm = _mm_cvtph_ps(_mm_cvtsi32_si128(bits));
        let d = _mm_cvtss_f32(dm);
        let m = _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(dm,dm));
        let mut sums = [_mm256_setzero_si256(); N];
        let mut mins = [0i32; N];
        for p in 0..4 {
            let bytes = _mm256_loadu_si256(b.as_ptr().add(16+32*p).cast());
            let low = _mm256_and_si256(bytes,mask);
            let high = _mm256_and_si256(_mm256_srli_epi16::<4>(bytes),mask);
            for (g,w) in [(2*p,low),(2*p+1,high)] {
                let (s,z) = scale_min(&b[4..16],g);
                let sc = _mm256_set1_epi32(s);
                for lane in 0..N {
                    let act = _mm256_loadu_si256(inputs[lane].q.as_ptr().add(i*256+g*32).cast());
                    let pairs = _mm256_maddubs_epi16(w,act);
                    let quads = _mm256_madd_epi16(pairs,ones);
                    sums[lane] = _mm256_add_epi32(sums[lane],_mm256_mullo_epi32(quads,sc));
                    mins[lane] += z*inputs[lane].sums[i*8+g];
                }
            }
        }
        for lane in 0..N {
            totals[lane] += d*horizontal(sums[lane]) as f32 - m*mins[lane] as f32;
        }
    }
    totals
}

fn open(path: &Path) -> File {
    let f = File::open(path).unwrap();
    assert_ne!(unsafe { fcntl(f.as_raw_fd(),48,1i32) }, -1, "F_NOCACHE failed");
    f
}

fn traverse<const N: usize>(path: &Path, mat: &Matrix, input: &[Input], paired: bool) -> Vec<[f32; N]> {
    let row_bytes = mat.width/256*BLOCK;
    let tile_rows = TILE/row_bytes;
    let tile_bytes = tile_rows*row_bytes;
    let mut f = open(path);
    f.seek(SeekFrom::Start(mat.offset)).unwrap();
    let mut output = vec![[0f32; N]; mat.rows];
    let compute = |bytes: &[u8], out: &mut [[f32; N]]| {
        let rows_per = out.len().div_ceil(WORKERS);
        thread::scope(|scope| {
            for (chunk, dest) in bytes.chunks(rows_per*row_bytes).zip(out.chunks_mut(rows_per)) {
                scope.spawn(move || {
                    for (row, dest) in chunk.chunks_exact(row_bytes).zip(dest) {
                        *dest = unsafe { project::<N>(row,input) };
                    }
                });
            }
        });
    };
    if !paired {
        let mut buf = vec![0;tile_bytes];
        for dest in output.chunks_mut(tile_rows) {
            let b = &mut buf[..dest.len()*row_bytes];
            f.read_exact(b).unwrap(); compute(b,dest);
        }
    } else {
        let (free_tx,free_rx) = sync_channel::<Vec<u8>>(2);
        let (ready_tx,ready_rx) = sync_channel::<(usize,Vec<u8>)>(1);
        for _ in 0..2 { free_tx.send(vec![0;tile_bytes]).unwrap(); }
        thread::scope(|scope| {
            let rows = mat.rows;
            let reader = scope.spawn(move || {
                for start in (0..rows).step_by(tile_rows) {
                    let count = (rows-start).min(tile_rows);
                    let mut buf = free_rx.recv().unwrap();
                    f.read_exact(&mut buf[..count*row_bytes]).unwrap();
                    ready_tx.send((start,buf)).unwrap();
                }
            });
            for (start,buf) in ready_rx {
                let count = (mat.rows-start).min(tile_rows);
                compute(&buf[..count*row_bytes],&mut output[start..start+count]);
                let _ = free_tx.send(buf);
            }
            reader.join().unwrap();
        });
    }
    output
}

fn arm<const N: usize>(path: &Path, m: &Matrix, x: &[Input; POS], tandem: bool) -> (Vec<f32>, f64) {
    assert_eq!(POS%N,0);
    let start = Instant::now();
    let mut output = vec![0f32; m.rows*POS];
    for p in (0..POS).step_by(N) {
        let y = traverse::<N>(path,m,&x[p..p+N],tandem);
        for (r,v) in y.iter().enumerate() { output[r*POS+p..r*POS+p+N].copy_from_slice(v); }
    }
    (output,start.elapsed().as_secs_f64())
}

fn check(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(),b.len());
    for (&u,&v) in a.iter().zip(b) {
        assert!(u.is_finite() && u.to_bits()==v.to_bits(),"shared output mismatch: {u} vs {v}");
    }
}

fn audit(path: &Path, m: &Matrix, x: &[Input;POS], actual: &[f32]) {
    let mut f = open(path);
    let rb = m.width/256*BLOCK;
    let mut buf = vec![0;rb];
    for r in [0,m.rows/2,m.rows-1] {
        f.seek(SeekFrom::Start(m.offset+(r*rb) as u64)).unwrap();
        f.read_exact(&mut buf).unwrap();
        for p in 0..POS {
            let (expected,magnitude) = reference(&buf,&x[p]);
            let error = (actual[r*POS+p] as f64-expected).abs();
            assert!(error <= 2e-6*magnitude.max(1.0),"reference mismatch {} row {r} position {p}: {error}",m.name);
        }
    }
}

fn main() {
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c"));
    let args: Vec<_> = env::args_os().collect();
    assert_eq!(args.len(),4);
    let path = Path::new(&args[1]);
    let meta = std::fs::metadata(path).unwrap();
    let full = args[3] == "full";
    let mats = matrices(Path::new(&args[2]),full,meta.len());
    println!("GLIMMER04 | {} real Q4_K FFN matrices | 8 deterministic signed-byte inputs | no inference",mats.len());
    println!("AVX2/F16C | 4 workers | F_NOCACHE | max 32 MiB staging | same packed bytes");
    let mut total = [0f64;4];
    let mut single_tandem = 0f64;
    let mut checked = 0usize;
    let mut payload = 0u64;
    for (i,m) in mats.iter().enumerate() {
        let x = inputs(m.width);
        let ((base,t0),(one,t1),(two,t2),(four,t4),(eight,t8)) = if i%2==0 {
            let b = arm::<1>(path,m,&x,false);
            let a = arm::<1>(path,m,&x,true);
            let c = arm::<2>(path,m,&x,true);
            let d = arm::<4>(path,m,&x,true);
            let e = arm::<8>(path,m,&x,true);
            (b,a,c,d,e)
        } else {
            let e = arm::<8>(path,m,&x,true);
            let d = arm::<4>(path,m,&x,true);
            let c = arm::<2>(path,m,&x,true);
            let a = arm::<1>(path,m,&x,true);
            let b = arm::<1>(path,m,&x,false);
            (b,a,c,d,e)
        };
        for y in [&one,&two,&four,&eight] { check(&base,y); }
        audit(path,m,&x,&base);
        checked += base.len();
        payload += (m.rows*m.width/256*BLOCK) as u64;
        for (a,b) in total.iter_mut().zip([t0,t2,t4,t8]) { *a += b; }
        single_tandem += t1;
        if !full || i%12==0 {
            println!("{} | single {:.3}s | tandem1 {:.3}s | shared2 {:.3}s | shared4 {:.3}s | shared8 {:.3}s | 8-way {:.2}x | PASS",m.name,t0,t1,t2,t4,t8,t1/t8);
        }
    }
    println!("Total | serial1 {:.3}s | tandem1 {:.3}s | shared2 {:.3}s | shared4 {:.3}s | shared8 {:.3}s",total[0],single_tandem,total[1],total[2],total[3]);
    println!("Same tandem schedule speedup | 2 {:.3}x | 4 {:.3}x | 8 {:.3}x",single_tandem/total[1],single_tandem/total[2],single_tandem/total[3]);
    println!("Packed payload per 8 outputs | single {} B | pair {} B | four {} B | eight {} B",payload*8,payload*4,payload*2,payload);
    println!("Verification | {checked} scores x 4 bitwise comparisons | {} independent scalar reference scores | PASS",mats.len()*3*POS);
    let after = std::fs::metadata(path).unwrap();
    assert_eq!(meta.len(),after.len()); assert_eq!(meta.modified().unwrap(),after.modified().unwrap());
    println!("5x inference target | NOT MEASURED | no tokens committed");
}
