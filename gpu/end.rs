fn main() {
    vision::verify();
    let a: Vec<_> = std::env::args().collect();
    let m = gguf::Model::open(Path::new(&a[1])).unwrap();
    let raw = fs::read(&a[1]).unwrap();
    let v = model::vocab(&raw);
    let seqs: Vec<_> = CAL.iter().map(|s| words(&v, s)).collect();
    assert_eq!(seqs.len(), 16);
    model::capture(&m, &seqs, &a[2]);
}
