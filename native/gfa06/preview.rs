use crate::color::*;
use std::{fmt::Write,fs,path::Path};

pub fn save(dir: &Path,q: &Grid) {
    let f = fit(2,q);
    let mut s = String::from(r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 632" width="840" height="632">
<rect width="840" height="632" fill="#101825"/>
<g font-family="system-ui, sans-serif" fill="#e6edf6">
<text x="36" y="38" font-size="22" font-weight="600">GFA06  /  Gate · first 8 × 32 grid</text>
<text x="36" y="64" font-size="14">Each pair of columns shows k and k + 16. Each row advances the field by three angular bins.</text>
"##);
    for (panel,title) in ["Original 4-bit codes","Predicted field (display clipped to 0–15)","Residuals · gray = exact, blue = negative, orange = positive, white border = escape"].iter().enumerate() {
        let top = 108+panel*164;
        writeln!(s,r#"<text x="36" y="{}" font-size="14">{title}</text>"#,top-10).unwrap();
        for r in 0..8 {
            for i in 0..32 {
                let k = i/2 + 16*(i%2);
                let v = q[r*32+k];
                let pred = f.at(r,k);
                let d = i32::from(v)-pred;
                let t = (d.abs()*22).min(135) as u8;
                let [a,b,c] = match panel {
                    0 => rgb(v),
                    1 => rgb(pred.clamp(0,15) as u8),
                    _ if d < 0 => [60,76+t/2,90+t],
                    _ if d > 0 => [92+t,83+t/3,58],
                    _ => [81,81,81],
                };
                let edge = if panel==2 && d.abs()>3 { "white" } else { "none" };
                writeln!(s,r##"<rect x="{}" y="{}" width="21" height="14" fill="#{a:02x}{b:02x}{c:02x}" stroke="{edge}"/>"##,
                    36+48*(i/2)+22*(i%2),top+16*r).unwrap();
            }
        }
    }
    s.push_str(r#"<text x="36" y="602" font-size="14">Blue → green → red maps codes 0 → 15. Quantization scales are stored separately.</text></g></svg>"#);
    fs::write(dir.join("field.svg"),s).unwrap();
}
