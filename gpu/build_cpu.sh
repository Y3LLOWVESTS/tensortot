set -eu
mkdir -p build/gpu01
awk '/^fn main\(\)/{exit} /^mod team;/{print "#[path=\"team.rs\"]"} /^    include!\("schedule.rs"/{print "    include!(\"../../gpu/capture.rs\");"} {print}' native/tt40/main.rs | sed 's|include!("|include!("../../native/tt40/|g;s|path="team.rs"|path="../../native/tt40/team.rs"|' > build/gpu01/cpu.rs
sed -i '' 's@../../native/tt40/../../gpu/capture.rs@../../gpu/capture.rs@' build/gpu01/cpu.rs
cat gpu/end.rs >> build/gpu01/cpu.rs
rustc --edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes build/gpu01/cpu.rs -o build/gpu01/cpu
