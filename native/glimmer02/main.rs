use std::{
    collections::{BTreeMap, HashSet},
    env, fs::{File, Metadata}, io::{self, BufReader, Read, Seek, Write},
    os::fd::AsRawFd, path::Path, time::Instant,
};

type R<T> = io::Result<T>;
const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;
const CHUNK: usize = 16 * MIB as usize;
fn bad(msg: impl Into<String>) -> io::Error { io::Error::new(io::ErrorKind::InvalidData, msg.into()) }
fn need(b: bool, msg: &str) -> R<()> { if b { Ok(()) } else { Err(bad(msg)) } }
fn mul(a: u64, b: u64) -> R<u64> { a.checked_mul(b).ok_or_else(|| bad("size overflow")) }
fn add(a: u64, b: u64) -> R<u64> { a.checked_add(b).ok_or_else(|| bad("offset overflow")) }

struct Reader { r: BufReader<File>, len: u64 }
impl Reader {
    fn bytes<const N: usize>(&mut self) -> R<[u8; N]> { let mut a = [0;N]; self.r.read_exact(&mut a)?; Ok(a) }
    fn u32(&mut self) -> R<u32> { Ok(u32::from_le_bytes(self.bytes()?)) }
    fn u64(&mut self) -> R<u64> { Ok(u64::from_le_bytes(self.bytes()?)) }
    fn pos(&mut self) -> R<u64> { self.r.stream_position() }
    fn skip(&mut self, n: u64) -> R<()> {
        let end = add(self.pos()?, n)?;
        need(end <= self.len, "truncated metadata")?;
        self.r.seek_relative(i64::try_from(n).map_err(|_| bad("skip overflow"))?)
    }
    fn string(&mut self) -> R<String> {
        let n = self.u64()?;
        need(n <= MIB, "metadata string exceeds 1 MiB")?;
        let mut v = vec![0; n as usize]; self.r.read_exact(&mut v)?;
        String::from_utf8(v).map_err(|_| bad("invalid string"))
    }
    fn skip_string(&mut self) -> R<()> { let n = self.u64()?; self.skip(n) }
    fn value(&mut self, ty: u32, keep: bool) -> R<String> {
        if ty == 9 {
            let item = self.u32()?;
            let n = self.u64()?;
            need(n <= 10_000_000 && item != 9, "invalid metadata array")?;
            if keep && n <= 256 {
                let mut values = Vec::new();
                for _ in 0..n { values.push(self.value(item, true)?); }
                return Ok(format!("[{}]", values.join(",")));
            }
            if item == 8 { for _ in 0..n { self.skip_string()?; } }
            else { self.skip(mul(n, width(item)?)?)?; }
            return Ok(format!("array({n})"));
        }
        if ty == 8 { return if keep { self.string() } else { self.skip_string()?; Ok(String::new()) }; }
        if !keep { self.skip(width(ty)?)?; return Ok(String::new()); }
        Ok(match ty {
            0 | 7 => self.bytes::<1>()?[0].to_string(),
            1 => (self.bytes::<1>()?[0] as i8).to_string(),
            2 => u16::from_le_bytes(self.bytes()?).to_string(),
            3 => i16::from_le_bytes(self.bytes()?).to_string(),
            4 => self.u32()?.to_string(),
            5 => i32::from_le_bytes(self.bytes()?).to_string(),
            6 => format!("f32bits:{:08x}", self.u32()?),
            10 => self.u64()?.to_string(),
            11 => i64::from_le_bytes(self.bytes()?).to_string(),
            12 => format!("f64bits:{:016x}", self.u64()?),
            _ => return Err(bad(format!("unsupported GGUF metadata type {ty}"))),
        })
    }
}
fn width(ty: u32) -> R<u64> {
    match ty { 0|1|7 => Ok(1), 2|3 => Ok(2), 4|5|6 => Ok(4), 10|11|12 => Ok(8), _ => Err(bad(format!("unsupported metadata type {ty}"))) }
}
fn quant(ty: u32) -> R<(&'static str,u64,u64)> {
    Ok(match ty {
        0 => ("F32",1,4), 1 => ("F16",1,2), 2 => ("Q4_0",32,18), 3 => ("Q4_1",32,20),
        6 => ("Q5_0",32,22), 7 => ("Q5_1",32,24), 8 => ("Q8_0",32,34),
        10 => ("Q2_K",256,84), 11 => ("Q3_K",256,110), 12 => ("Q4_K",256,144),
        13 => ("Q5_K",256,176), 14 => ("Q6_K",256,210), 15 => ("Q8_K",256,292),
        30 => ("BF16",1,2), _ => return Err(bad(format!("unsupported tensor type {ty}"))),
    })
}
#[derive(Debug)]
struct Tensor { name: String, shape: Vec<u64>, kind: &'static str, offset: u64, size: u64, elements: u64, layer: Option<u32> }
#[derive(Default)]
struct Group { count: u64, bytes: u64, start: u64, end: u64 }
impl Group {
    fn put(&mut self, t: &Tensor) {
        if self.count == 0 { self.start = t.offset; }
        self.count += 1; self.bytes += t.size; self.start = self.start.min(t.offset); self.end = self.end.max(t.offset+t.size);
    }
}
fn inventory(path: &Path, output: &Path, meta: &Metadata) -> R<(u64,u64)> {
    let mut r = Reader { r: BufReader::with_capacity(128*1024, File::open(path)?), len: meta.len() };
    need(r.bytes::<4>()? == *b"GGUF" && r.u32()? == 3, "expected little-endian GGUF v3")?;
    let nt = r.u64()?; let nk = r.u64()?;
    need(nt > 0 && nt <= 100_000 && nk <= 100_000, "directory limits")?;
    let mut model = BTreeMap::new();
    for _ in 0..nk {
        let key = r.string()?; let ty = r.u32()?;
        let keep = key.starts_with("general.") || key.starts_with("muse-glimmer.");
        let value = r.value(ty, keep)?;
        if keep { need(model.insert(key, value).is_none(), "duplicate metadata key")?; }
    }
    need(model.get("general.architecture").is_some_and(|v| v == "muse-glimmer"), "expected muse-glimmer architecture")?;
    let blocks: u32 = model.get("muse-glimmer.block_count").ok_or_else(|| bad("missing block count"))?.parse().map_err(|_| bad("invalid block count"))?;
    need((1..=10000).contains(&blocks), "invalid block count")?;
    let alignment: u64 = model.get("general.alignment").map(String::as_str).unwrap_or("32").parse().map_err(|_| bad("invalid alignment"))?;
    need(alignment.is_power_of_two() && alignment <= MIB, "invalid alignment")?;
    let mut names = HashSet::new();
    let mut tensors = Vec::new();
    for _ in 0..nt {
        let name = r.string()?;
        need(!name.contains(['\t','\r','\n']) && names.insert(name.clone()), "invalid or duplicate name")?;
        let rank = r.u32()?; need((1..=4).contains(&rank), "invalid rank")?;
        let mut shape = Vec::new(); for _ in 0..rank { shape.push(r.u64()?); }
        let (kind, block, bytes) = quant(r.u32()?)?;
        let offset = r.u64()?;
        need(shape.iter().all(|&d| d > 0) && shape[0] % block == 0, "invalid tensor dimensions")?;
        need(offset % alignment == 0, "unaligned tensor")?;
        let elements = shape.iter().try_fold(1u64, |n,&d| mul(n,d))?;
        let size = mul(elements/block, bytes)?;
        let layer = name.strip_prefix("blk.").map(|s| s.split('.').next().unwrap().parse::<u32>().map_err(|_| bad("invalid layer name"))).transpose()?;
        if let Some(i) = layer { need(i < blocks, "invalid layer index")?; }
        tensors.push(Tensor { name, shape, kind, offset, size, elements, layer });
    }
    let base = add(r.pos()?, alignment-1)? & !(alignment-1);
    tensors.sort_unstable_by_key(|t| t.offset);
    let mut prev = base;
    let mut payload = 0u64; let mut params = 0u64;
    let mut layers = BTreeMap::<u32, Group>::new();
    let mut kinds = BTreeMap::<&str, Group>::new();
    let mut global = Group::default();
    let mut file = File::create(output.join("tensors.tsv"))?;
    writeln!(file,"name\ttype\tdimensions\tfile_offset\tbytes\telements")?;
    for t in &mut tensors {
        t.offset = add(base, t.offset)?;
        let end = add(t.offset,t.size)?;
        need(t.offset >= prev && end <= meta.len(), "overlap or truncated tensor")?;
        prev = end;
        payload = add(payload,t.size)?; params = add(params,t.elements)?;
        if let Some(i) = t.layer { layers.entry(i).or_default().put(t); } else { global.put(t); }
        kinds.entry(t.kind).or_default().put(t);
        writeln!(file,"{}\t{}\t{}\t{}\t{}\t{}",t.name,t.kind,t.shape.iter().map(u64::to_string).collect::<Vec<_>>().join("x"),t.offset,t.size,t.elements)?;
    }
    need(layers.len() == blocks as usize, "missing layer")?;
    let mut md = File::create(output.join("metadata.tsv"))?;
    for (k,v) in &model { writeln!(md,"{k}\t{}",v.replace(['\n','\r','\t']," "))?; }
    let mut ld = File::create(output.join("layers.tsv"))?;
    writeln!(ld,"layer\ttensors\tbytes\tstart\tend\tspan_bytes")?;
    for (i,g) in &layers { writeln!(ld,"{i}\t{}\t{}\t{}\t{}\t{}",g.count,g.bytes,g.start,g.end,g.end-g.start)?; }
    let largest = tensors.iter().max_by_key(|t| t.size).ok_or_else(|| bad("no tensors"))?;
    let max_layer = layers.values().map(|g|g.bytes).max().unwrap();
    let adjacent = (0..blocks-1).map(|i|layers[&i].bytes+layers[&(i+1)].bytes).max().unwrap_or(max_layer);
    println!("GGUF v3 | {} layers | {} tensors | {} stored elements | {} payload bytes",blocks,nt,params,payload);
    for key in ["embedding_length","feed_forward_length","attention.head_count","attention.head_count_kv","attention.sliding_window","attention.key_length","attention.value_length"] {
        if let Some(v)=model.get(&format!("muse-glimmer.{key}")) { println!("{key} = {v}"); }
    }
    for (kind,g) in &kinds { println!("{kind:5} | {:3} tensors | {} MiB",g.count,g.bytes/MIB); }
    println!("Layer payload min/max {} / {} MiB | largest adjacent pair {} MiB",layers.values().map(|g|g.bytes).min().unwrap()/MIB,max_layer/MIB,adjacent/MIB);
    println!("Global tensors {} MiB | largest {} {} MiB | explicit output {}",global.bytes/MIB,largest.name,largest.size/MIB,names.contains("output.weight"));
    println!("Directory and padding {} bytes | checked nonoverlapping tensor ranges",meta.len()-payload);
    Ok((payload,max_layer))
}

#[cfg(target_os="macos")]
fn disable_cache(f: &File) -> R<()> {
    unsafe extern "C" { fn fcntl(fd: std::ffi::c_int, cmd: std::ffi::c_int, ...) -> std::ffi::c_int; }
    if unsafe { fcntl(f.as_raw_fd(),48,1 as std::ffi::c_int) } == -1 { Err(io::Error::last_os_error()) } else { Ok(()) }
}
#[cfg(not(target_os="macos"))]
fn disable_cache(_: &File) -> R<()> { Err(bad("F_NOCACHE benchmark requires macOS")) }

fn scan(path: &Path, len: u64, payload: u64, max_layer: u64) -> R<()> {
    let mut f = File::open(path)?; disable_cache(&f)?;
    let mut buf = vec![0u8;CHUNK];
    let start = Instant::now();
    let mut left = len; let mut sample = 0u64;
    let mut next = 4 * GIB;
    let mut max_read_us = 0;
    while left > 0 {
        let n = left.min(CHUNK as u64) as usize;
        let t = Instant::now(); f.read_exact(&mut buf[..n])?;
        max_read_us = max_read_us.max(t.elapsed().as_micros());
        sample = sample.rotate_left(7) ^ u64::from_le_bytes(buf[..8].try_into().unwrap()) ^ buf[n-1] as u64;
        left -= n as u64;
        if len-left >= next { println!("Read {} GiB / {} GiB", (len-left)/GIB,len.div_ceil(GIB)); next += 4*GIB; }
    }
    let ms = start.elapsed().as_millis().max(1);
    let bps = len as u128 * 1000 / ms;
    println!("SSD read | F_NOCACHE | 16 MiB buffer | {len} bytes | {ms} ms | {} MB/s | max chunk {} ms | sample {:016x}",bps/1_000_000,max_read_us/1000,sample);
    println!("Projected I/O only (assumes full payload traversal and same bandwidth):");
    for pinned_gib in 0..=3 {
        let pinned = pinned_gib * GIB;
        let read = payload.saturating_sub(pinned);
        let pass_ms = read as u128 * 1000 / bps.max(1);
        println!("resident {pinned_gib} GiB | {} MiB/read | {} ms/pass | double-layer staging up to {} MiB",read/MIB,pass_ms,max_layer*2/MIB);
    }
    Ok(())
}
fn main() -> R<()> {
    let a: Vec<_> = env::args_os().collect();
    need(a.len() == 4, "usage: glimmer02 MODEL RUN_DIR inventory|scan")?;
    let path = Path::new(&a[1]); let output = Path::new(&a[2]);
    let meta = std::fs::metadata(path)?;
    need(meta.is_file(), "not a regular file")?;
    let (payload,max_layer) = inventory(path,output,&meta)?;
    match a[3].to_str() {
        Some("inventory") => {},
        Some("scan") => scan(path,meta.len(),payload,max_layer)?,
        _ => return Err(bad("unknown mode")),
    }
    let after = std::fs::metadata(path)?;
    need(meta.len()==after.len() && meta.modified()? == after.modified()?, "source model changed")?;
    Ok(())
}
