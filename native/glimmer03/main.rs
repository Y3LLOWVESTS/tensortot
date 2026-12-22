use std::{
    env,
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    os::fd::AsRawFd,
    sync::mpsc::sync_channel,
    thread,
    time::Instant,
};

const MIB: usize = 1024 * 1024;
const LAYER: usize = 272_311_296;
const START: u64 = 1_526_086_048;
const FILE_SIZE: u64 = 15_686_273_440;

unsafe extern "C" {
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
}

fn open(path: &str) -> io::Result<File> {
    let mut f = File::open(path)?;
    assert_eq!(f.metadata()?.len(), FILE_SIZE);
    if unsafe { fcntl(f.as_raw_fd(), 48, 1i32) } == -1 {
        return Err(io::Error::last_os_error());
    }
    f.seek(SeekFrom::Start(START))?;
    Ok(f)
}

fn consume(buf: &[u8], rounds: usize) -> u64 {
    let mut total = 0u64;
    for r in 0..rounds {
        let mut sums = [0u64; 4];
        for b in buf.chunks_exact(32) {
            for j in 0..4 {
                let x = u64::from_le_bytes(
                    b[j*8..j*8+8].try_into().unwrap()
                );
                sums[j] = sums[j].wrapping_add(
                    x.rotate_left((r % 64) as u32)
                );
            }
        }
        for b in buf.chunks_exact(32).remainder() {
            sums[0] = sums[0].wrapping_add(*b as u64);
        }
        total = total.wrapping_add(
            sums.into_iter().fold(0u64, u64::wrapping_add)
        );
    }
    std::hint::black_box(total)
}

fn serial(
    path: &str,
    layers: usize,
    rounds: usize
) -> io::Result<(Vec<u64>, f64)> {
    let mut f = open(path)?;
    let mut buf = vec![0u8; LAYER];
    let mut checks = Vec::new();
    let start = Instant::now();
    for _ in 0..layers {
        f.read_exact(&mut buf)?;
        checks.push(consume(&buf, rounds));
    }
    Ok((checks, start.elapsed().as_secs_f64()))
}

fn tandem(
    path: &str,
    layers: usize,
    rounds: usize
) -> io::Result<(Vec<u64>, f64)> {
    let mut f = open(path)?;
    let a = vec![0u8; LAYER];
    let c = vec![0u8; LAYER];
    let (free_tx, free_rx) = sync_channel::<Vec<u8>>(2);
    let (ready_tx, ready_rx) =
        sync_channel::<(usize, Vec<u8>)>(1);

    free_tx.send(a).unwrap();
    free_tx.send(c).unwrap();

    let start = Instant::now();

    let reader = thread::spawn(move || -> io::Result<()> {
        for i in 0..layers {
            let mut buf = free_rx.recv().unwrap();
            f.read_exact(&mut buf)?;
            if ready_tx.send((i, buf)).is_err() {
                break;
            }
        }
        Ok(())
    });

    let mut checks = Vec::new();

    for (i, buf) in ready_rx {
        assert_eq!(i, checks.len());
        checks.push(consume(&buf, rounds));
        let _ = free_tx.send(buf);
    }

    reader.join().unwrap()?;
    assert_eq!(checks.len(), layers);

    Ok((checks, start.elapsed().as_secs_f64()))
}

fn main() -> io::Result<()> {
    let args: Vec<String> = env::args().collect();
    assert_eq!(args.len(), 3);

    let path = &args[1];
    let layers: usize = args[2].parse().unwrap();
    assert!((1..=52).contains(&layers));

    println!("GLIMMER03 | {layers}/52 layers");
    println!("Payload per pass: {} bytes", layers * LAYER);
    println!("Tandem buffers: {} MiB", 2 * LAYER / MIB);
    println!("F_NOCACHE | original packed weights");
    println!("Byte-processing proxy | not inference");

    for rounds in [1, 4] {
        let (a, s1) = serial(path, layers, rounds)?;
        let (b, t1) = tandem(path, layers, rounds)?;
        let (c, t2) = tandem(path, layers, rounds)?;
        let (d, s2) = serial(path, layers, rounds)?;

        assert_eq!(a, b);
        assert_eq!(a, c);
        assert_eq!(a, d);

        let serial = (s1 + s2) / 2.0;
        let tandem = (t1 + t2) / 2.0;

        println!(
            "Rounds {rounds} | Serial {:.3}s | Tandem {:.3}s | {:.3}x",
            serial, tandem, serial / tandem
        );
        println!(
            "Mirrored ratios {:.3}x / {:.3}x | {layers}/{layers} checks PASS",
            s1 / t1, s2 / t2
        );
    }

    Ok(())
}
