#[derive(Default)]
struct Differential {
    prev: Vec<(u16, i64)>,
    older: Vec<(u16, i64)>,
}
impl Differential {
    fn rank(&mut self, s: &Scratch, base: usize, order: usize) -> usize {
        let peak = i64::from(s.score[base]).max(1);
        let mut now = Vec::with_capacity(s.touched.len());
        for &id in &s.touched {
            let raw = i64::from(s.score[id as usize]);
            if raw > 0 { now.push((id, raw * 4096 / peak)); }
        }
        now.sort_unstable_by_key(|x| x.0);
        now.dedup_by_key(|x| x.0);
        let get = |a: &[(u16,i64)], id: u16| -> i64 {
            a.binary_search_by_key(&id, |x| x.0).ok().map_or(0, |i| a[i].1)
        };
        let mut best = (i64::MIN, base);
        for &(id, x) in &now {
            let p = get(&self.prev, id);
            let q = get(&self.older, id);
            let d = if self.prev.is_empty() { 0 } else { x-p };
            let a = if self.older.is_empty() { 0 } else { d-(p-q) };
            let odd = match order { 1 => d/4, 2 => d/4+a/8, _ => 0 };
            let fa = x + odd.clamp(-1024,1024);
            let fc = x - odd.clamp(-1024,1024);
            let score = (fa+fc)/2 + (fa-fc)/2;
            if score > best.0 || (score == best.0 && (id as usize) < best.1) {
                best = (score,id as usize);
            }
        }
        self.older = std::mem::replace(&mut self.prev, now);
        best.1
    }
}
