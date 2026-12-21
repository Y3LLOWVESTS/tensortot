const MODEL35: &str = "6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04";
const B35: usize = D / 32;
const SIDE35: usize = F / 32;
const TILES35: usize = SIDE35 * B35 * 2;
const N35: usize = 32;
const ARMS35: [&str; 3] = ["Three", "Full16", "Half8"];
const LAYOUT35: &str =
    "TT35.1:q4_0:gate0+up0:stripe32,block,side,half16,quartet,row,01/23,opposite+8";
#[derive(Clone, Debug, PartialEq)]
struct Recipe35 {
    version: u32,
    digest: &'static str,
    order: &'static str,
    rows: usize,
    cols: usize,
    stripe: usize,
    block: usize,
    code_len: usize,
    half_off: usize,
    half_len: usize,
    checksum: u64,
}
impl Recipe35 {
    fn new(digest: &str) -> Self {
        assert_eq!(digest, MODEL35, "unexpected model identity");
        let n = 2 * F * D / 2;
        Self {
            version: 1,
            digest: MODEL35,
            order: LAYOUT35,
            rows: 2 * F,
            cols: D,
            stripe: 32,
            block: 32,
            code_len: n,
            half_off: n,
            half_len: 2 * F * B35 * 2,
            checksum: 0,
        }
    }
    fn summary(&self) -> String {
        format!("format\t{}\nversion\t{}\nmodel\t{}\nrows\t{}\ncolumns\t{}\nstripe_rows\t{}\nblock_columns\t{}\ncode_offset\t0\ncode_bytes\t{}\nfp16_offset\t{}\nfp16_bytes\t{}\nexpanded_scale_bytes\t{}\npayload_fnv1a64\t{:016x}\n",self.order,self.version,self.digest,self.rows,self.cols,self.stripe,self.block,self.code_len,self.half_off,self.half_len,2*self.half_len,self.checksum)
    }
}
#[inline(always)]
fn tile35(row: usize, b: usize) -> usize {
    (((row % F) / 32) * B35 + b) * 2 + row / F
}
