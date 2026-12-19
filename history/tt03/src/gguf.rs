// Only the little-endian GGUF v3 subset needed by the two development files.
use std::collections::HashSet;
use std::io::{self, ErrorKind};
use std::path::Path;

type R<T> = io::Result<T>;
fn bad(s: &str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, s.to_owned())
}
fn require(ok: bool, s: &str) -> R<()> {
    if ok {
        Ok(())
    } else {
        Err(bad(s))
    }
}
struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn bytes(&mut self, n: usize) -> R<&'a [u8]> {
        let (p, q) = self
            .0
            .split_at_checked(n)
            .ok_or_else(|| bad("truncated GGUF"))?;
        self.0 = q;
        Ok(p)
    }
    fn tag(&mut self) -> R<u32> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn len(&mut self) -> R<usize> {
        usize::try_from(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
            .map_err(|_| bad("length"))
    }
    fn string(&mut self) -> R<&'a [u8]> {
        let n = self.len()?;
        self.bytes(n)
    }
    fn skip(&mut self, ty: u32, n: usize) -> R<()> {
        let width = match ty {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => {
                require(n <= 2_000_000, "string limit")?;
                for _ in 0..n {
                    self.string()?;
                }
                return Ok(());
            }
            _ => return Err(bad("unsupported metadata type")),
        };
        self.bytes(n.checked_mul(width).ok_or_else(|| bad("array size"))?)?;
        Ok(())
    }
}
pub struct Tensor {
    pub name: String,
    pub kind: u32,
    pub rank: u32,
    pub width: usize,
    pub rows: usize,
    pub stride: usize,
    pub offset: usize,
}
impl Tensor {
    pub fn data<'a>(&self, model: &'a Model) -> &'a [u8] {
        &model.data[self.offset..self.offset + self.stride * self.rows]
    }
}
pub struct Model {
    data: Vec<u8>,
    pub tensors: Vec<Tensor>,
}
impl Model {
    pub fn open(path: &Path) -> R<Self> {
        let meta = std::fs::metadata(path)?;
        require(
            meta.is_file() && meta.len() <= 160 * 1024 * 1024,
            "expected a development model up to 160 MiB",
        )?;
        let data = std::fs::read(path)?;
        let mut r = Reader(&data);
        require(
            r.bytes(4)? == b"GGUF" && r.tag()? == 3,
            "need little-endian GGUF v3",
        )?;
        let nt = r.len()?;
        let kv = r.len()?;
        require((1..=10000).contains(&nt) && kv <= 10000, "directory limits")?;
        let mut alignment = None;
        for _ in 0..kv {
            let key = r.string()?;
            let ty = r.tag()?;
            if key == b"general.alignment" {
                require(ty == 4 && alignment.is_none(), "invalid alignment field")?;
                alignment = Some(r.tag()? as usize);
            } else if ty == 9 {
                let item = r.tag()?;
                let count = r.len()?;
                r.skip(item, count)?
            } else {
                r.skip(ty, 1)?
            }
        }
        let a = alignment.unwrap_or(32);
        require(a.is_power_of_two() && (8..=65536).contains(&a), "alignment")?;
        let mut names = HashSet::new();
        let mut tensors = Vec::with_capacity(nt);
        for _ in 0..nt {
            let s = r.string()?;
            require(
                !s.is_empty() && s.len() <= 128 && names.insert(s),
                "tensor name",
            )?;
            let name = std::str::from_utf8(s)
                .map_err(|_| bad("tensor name"))?
                .to_owned();
            let rank = r.tag()?;
            require(matches!(rank, 1 | 2), "only vector and matrix tensors")?;
            let width = r.len()?;
            let rows = if rank == 2 { r.len()? } else { 1 };
            let kind = r.tag()?;
            let (group, bytes) = match kind {
                0 => (1, 4),
                2 => (32, 18),
                6 => (32, 22),
                8 => (32, 34),
                12 => (256, 144),
                14 => (256, 210),
                _ => return Err(bad("unsupported storage type")),
            };
            let offset = r.len()?;
            require(
                width > 0 && rows > 0 && width % group == 0 && offset % a == 0,
                "tensor geometry",
            )?;
            let stride = (width / group)
                .checked_mul(bytes)
                .ok_or_else(|| bad("row size"))?;
            tensors.push(Tensor {
                name,
                kind,
                rank,
                width,
                rows,
                stride,
                offset,
            });
        }
        let base = (data.len() - r.0.len()).next_multiple_of(a);
        tensors.sort_by_key(|t| t.offset);
        let mut end = base;
        for t in &mut tensors {
            t.offset = t
                .offset
                .checked_add(base)
                .ok_or_else(|| bad("file offset"))?;
            require(
                t.offset >= end
                    && t.offset <= data.len()
                    && t.rows <= (data.len() - t.offset) / t.stride,
                "overlap or extent",
            )?;
            end = t.offset + t.stride * t.rows;
        }
        Ok(Self { data, tensors })
    }
    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.tensors.iter().find(|t| t.name == name)
    }
}
