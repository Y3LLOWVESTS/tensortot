**Copy the entire Bash block below into Terminal once on the same Intel Mac.** It checks the branch and source, installs the tested Rust files, guide and evidence into `~/Desktop/tensortot`, then launches the combined test. It refuses to replace existing TT04 files.

The Mac disconnected before the installer could be run. It needs the Rust files already written under `~/Documents/ChatGPT/K8DNZ/tensortot`. After installation the Desktop repo runs independently. The optional local llama-server comparison can fail if the system blocks its private socket.

## Install and run

```bash
bash <<'TT04_INSTALL'
set -euo pipefail
umask 077
src="$HOME/Documents/ChatGPT/K8DNZ/tensortot"
cd "$HOME/Desktop/tensortot"
[[ "$(git branch --show-current)" == vision/fixed-frustum-v1 ]] || { echo "Switch to vision/fixed-frustum-v1 first."; exit 1; }
[[ -f "$src/native/tt04/src/anchor.rs" && -f "$src/native/tt04/native.sh" ]] || { echo "TT04 source missing in $src"; exit 1; }
for f in src/{blocks,gguf,vision}.rs; do cmp "$src/$f" "$f"; done
for d in native scripts docs evidence build; do [[ ! -L "$d" ]] && mkdir -p "$d" || exit 1; done
for dest in native/tt04 scripts/tt04.sh docs/TT04.md docs/TT03-plan.md evidence/tt04; do
 if [[ -e "$dest" || -L "$dest" ]]; then echo "Already present $dest. No overwrites."; exit 1; fi
done
root="$PWD"
stage="$(mktemp -d "$root/build/tt04-install.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage"/{native,scripts,docs,evidence/tt04,src}
cp -R "$src/native/tt04" "$stage/native/"
cp "$src/docs/TT03-plan.md" "$stage/docs/"
cp src/{blocks,gguf,vision}.rs "$stage/src/"
for f in decode.tsv verify.tsv head.txt cases.tsv field.tsv operator.tsv; do
 if [[ -f "$src/runs/tt04-check/$f" ]]; then cp "$src/runs/tt04-check/$f" "$stage/evidence/tt04/"; fi
done
cat > "$stage/evidence/tt04/summary.txt" <<'TT04_EVIDENCE'
TT04 first development measurements, Intel Mac, Rust 1.96.1, separate exact and field launches
Exact 768 tokens per arm | TT03 885.0 fast-pick 840.5 byte-body 877.1 suffix 708.3 tok/s
6,144,000 bit-equal scores in the untimed audit. All timed IDs matched the 3 frozen 64-token responses.
Median paired ratios vs TT03 1.003x 1.000x 0.815x | suffix 16 accepted of 320 proposed in 44 rounds
Byte-body +2,612,736 bytes, setup incl. second decoder 12 ms | boy gap +0.020344
Ideal verification only, m=16 | previous 1.772x joint 1.871x | 10x budget -7.97 ms | rollback passed
Fresh evaluation | two groups, update relative error and changed decisions
Layer 0 | best pair 75.8% 10/48 | mapped 72.9% 16/48 | PCA 73.0% 19/48
Layer 5 | best pair 74.3% 15/48 | mapped 55.5% 21/48 | PCA 55.2% 20/48
Layer 2 | best pair 82.9% 10/48 | mapped 83.5% 10/48 | PCA 83.5% 10/48
Native screen blocked at private socket bind. No native comparison or transfer result credited.
Keep TT03 for generation. No exact replacement or model-wide compression demonstrated.
TT04_EVIDENCE
cat > "$stage/docs/TT04.md" <<'TT04_GUIDE'
# TT04 · One-run guide

Use this from the tensortot repository on the vision/fixed-frustum-v1 branch. This is the working entry point after TT03. The historical plan in [TT03-plan.md](TT03-plan.md) describes the older, external kit. The standalone Rust program here includes its own decoder, frozen token fixtures and comparison adapters. It uses the repository's src/{blocks,gguf,vision}.rs. It never reads TT02, TT03, K8DNZ or a temporary results folder from an earlier launch.

## Quick start

    cd "$HOME/Desktop/tensortot" &&
    bash scripts/tt04.sh

Use an Intel Mac with AVX2, Rust 1.96.1 or compatible, Git, Bash and standard macOS tools. No network download, Cargo packages, Ollama account or running Ollama service is required. Use AC power and close other CPU-heavy work for comparable timings.

| Command from repo root | Work |
|---|---|
| `bash scripts/tt04.sh` | Run all experiments once. Includes optional native comparison. |
| `bash scripts/tt04.sh review` | Print the latest successful local summary, or bundled evidence on a fresh installation. |
| `bash scripts/tt04.sh review evidence/tt04` | Read the packaged measurement. |
| `bash scripts/tt04.sh exact` | Four live greedy decoders, head bounds, verification and rollback. |
| `bash scripts/tt04.sh field` | Calibration, routing, operator timing and single-position replay only. |
| `bash scripts/tt04.sh native` | Retry only the optional CPU llama-server screen. |
| `TT04_NATIVE=0 bash scripts/tt04.sh` | All Rust work including both weight inventories, with no server launch. |

The runner prints a short summary. Each successful build is cached by compiler, source and machine identity under build/tt04. Results go to a unique runs/tt04/launch.* directory, with its relative path in runs/tt04/latest. Both are ignored. To share a run, send summary.txt first. The small tables are enough to review a surprising number.

### Local checkpoints

The runner looks in models/ first. On first use it copies verified local files from Downloads, or from TINY_GGUF and SMOL_GGUF if set. Existing caches take precedence and are never overwritten. The source models are read-only. Allow about 119 MiB of disk for both copies. Keep models/, runs/ and build/ ignored. No model belongs in a commit or installer.

| File | Requirement | SHA-256 |
|---|---|---|
| stories15M-q4_0.gguf | Required | 6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04 |
| SmolLM2-135M-Instruct-Q4_K_M.gguf | Optional transfer screen | 2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d |

A wrong TinyStories digest stops the experiment. A missing or different SmolLM2 file skips that part. If a cached file fails its check, inspect it with shasum and move it aside before retrying with the correct source. The optional server uses the installed Ollama app's llama-server or SERVER, jq and curl. It starts a short-lived CPU-only process with a private Unix socket in a temporary directory, offline with no TCP listener requested. It stops only its own child. If unavailable, inspect native.log. The Rust report remains valid. A separate native-only run signals failure on an incomplete screen.

## How to read the numbers

**Exact decoding** uses three fixed TinyStories prefixes, one active sequence, four synchronous partitions, context 128, greedy selection with first-ID ties, 64 committed outputs per prompt and four rotated rounds. Count/time is pooled across 768 outputs per arm. Each pair compares the same prompt and repetition. The timer starts before the final pending prompt token. It includes the forward pass, selection, history, proposal, rejection, cache rewind and incomplete tail. Loading, packing, allocation of initial cache and scratch, prefix fill and audits are separate. An early EOS fails the frozen 64-ID comparison.

- TT03 uses the fused body and eight-row head. Fast-pick changes the maximum reduction. Byte-body also expands signed four-bit codes once into signed bytes, preserving order and scales. Compare byte-body to fast-pick to isolate the packing change. Both consume the original weights. Additional work buffers increase RAM.
- Suffix finds the longest recent matching suffix of length 2–6 and proposes up to eight past IDs. Fewer than three guesses use direct greedy decoding. The original model scores the pending token and candidates causally, commits through the first correction or bonus, and rewinds speculative KV slots. No saved answer is passed to the proposer.
- The untimed audit checks 192 distinct positions × 32,000 logits against the reference projection, full hidden-state equality for the expanded body and saved greedy IDs. Every timed response checks IDs. The boy fixture keeps decision 2 with ID 471 versus 750. A same-runtime Rust match cannot settle cross-engine parity.
- The ideal verifier separately prices 16 free correct guesses plus one token at two depths on three prefixes with three rotations. The joint kernel shares each weight load among four positions. It verifies every unique score in the full panels, handles the one-position tail conventionally and tests a forced wrong guess and rewind. A negative budget means verification alone exceeded one tenth of serial time. The ideal ratio earns no committed-token credit.
- The bound screen uses 24 positions and a free true winning score. For each remaining Q8 block use the ceiling of the integer Cauchy–Schwarz dot bound, the actual absolute scale product and outward rounding through the native adds. Reject only strictly below the winner. Check every result against the full score. No rows are skipped in live decoding. The maximum saved code fraction ignores all bound overhead.

**Field experiment** keeps the integer fixed-v1 dynamics, opposite samples, ramp twin and timing rejection separate from floating-point model adapters. Bank placement, learned signs, projections and router are experimental assumptions. An analytic ramp producing the same samples gets equal credit. The measured 192-byte regular generator from TT03 says nothing about the storage required to reconstruct pretrained weights.

1. Reuse six training starts for 384 positions. Freeze the same 16-feature ridge procedure for layers 0, 5 and middle layer 2. Each layer learns its own coefficients on calibration only. The old three starts provide 192 diagnostic positions. Three additional starts provide up to 48 evaluation positions and never fit a coefficient. These starts are now used evidence. Reserve other prompts for later confirmation.
2. Split 768 nonlinear products into 24 physical groups of 32. Dequantize the actual down projection D. Test static influence, magnitude, column-norm influence, greedy residual selection and all 276 pairs. An oracle sees true products. The best pair minimizes local squared update error among two-group zero-fill candidates. It need not minimize token changes.
3. Compare orbit, shuffled coordinates, sign-only, learned mapped waves and PCA at 1, 2, 3 and 6 groups. The mapping assigns the strongest learned directions to high-magnitude wave samples. The router fits the gain from correcting each group on the training data. The anchor predicts products from 16 features plus intercept and precomputes their down projection. Add D for selected groups times the difference between true and predicted products. The live operator actually computes selected gate/up rows and reads only those corrections. It checks against a dense simulation including the all-group limit within floating-point tolerance.
4. Replay a single changed update at the original prefix on every fresh position and every sixteenth old position for selected two-group candidates. Run the remaining layers and head. Restore the exact KV slot before continuing. A full update must recover identical scores, and a deliberately shifted address must perturb them. The suffix of the generated story always comes from the reference. These are local sensitivity tests. They cannot establish perplexity or quality on free-running output.
5. Reject direct replacement for any changed ID or over 5% aggregate relative update error. Even a clean sample needs a proof or full verification to enter exact generation. Single-operator times include feature computation, selection, actual partial weights and corrections on 64 calibration vectors, three rotations. They exclude fitting. Dense uses the four-partition decoder while the candidate runs serially. Report microseconds separately from token throughput.

Each anchor uses 91,940 bytes of f32 coefficients and features per layer, plus 884,736 bytes per layer for the shared expanded down columns and access to the original gate/up rows. These are payload counts, excluding allocations and temporary arrays. The experiment retains the original model. The inventory estimates same-tensor row deduplication with a two- or four-byte index per row, capped by the raw fallback. It excludes headers, alignment and other tensors. The aligned-code count ignores scale metadata and tests equal block columns within each body matrix. It is a structural screen. No compressed GGUF is produced.

## What to keep

| File | Interpretation |
|---|---|
| summary.txt, build.txt | Short result and compiler, machine, revision, source and checkpoint hashes |
| decode.tsv, verify.tsv | Raw per-arm elapsed ns, speculative acceptance and ideal costs |
| head.txt | Expanded versus packed body bytes and upper bounds on omitted head reads |
| cases.tsv, field.tsv | Prefix IDs, counts, relative L2 update and residual errors, per-position p95, zero denominators, changed winners and first mismatch, max logit error, gap between distinct head rows. When replayed is zero the decision columns are unmeasured. |
| operator.tsv | Per-arm times in ns for 64 FFN calls and parameter payload |
| tiny-reuse.tsv, smol-reuse.tsv | Matrix inventory with paid row maps |
| native.jsonl, native.log | Optional same-prefix boy probe and two short SmolLM2 prompts, comparing native stock versus n-gram with token and stop checks. Server timing has different boundaries from the Rust loop. |

Source lives in native/tt04/src. Exact evaluation is in exact.rs, expanded.rs and joint.rs. The isolated field study is in field.rs, basis.rs and anchor.rs. paths.rs compiles deterministic samples. transfer.rs performs the inventories. The baseline folder holds TT02 model and projection code, frozen response fixtures, and archived TT03 timing rows. The Rust codebundle script includes source but omits docs and fixture files. Keep the full repo paths in Git together, including docs, native/tt04, scripts/tt04.sh, evidence/tt04 and the existing src modules.

Promote no timing result on a single launch. Only repeat a plausible exact win. Look for at least 5% median paired gain in two independent launches with matching IDs and no consistent prompt regression. Comparing to Ollama or extrapolating to a larger model requires its own matched runtime and workload.
TT04_GUIDE
cat > "$stage/scripts/tt04.sh" <<'TT04_RUNNER'
set -euo pipefail
umask 077
export LC_ALL=C
cd "$(dirname "$0")/.."
mode="${1:-all}"
case "$mode" in
 review)
  path="${2:-}"
  if [[ -z "$path" && -f runs/tt04/latest ]]; then path="$(cat runs/tt04/latest)"; fi
  cat "${path:-evidence/tt04}/summary.txt"
  exit 0 ;;
 all|field|exact|native) ;;
 *) echo 'Use all, exact, field, native or review [run-directory]' >&2; exit 2 ;;
esac
fail(){ printf 'TT04 stopped. %s\n' "$*" >&2; exit 1; }
[[ "$(uname -sm)" == "Darwin x86_64" ]] && sysctl -n machdep.cpu.leaf7_features | grep -qi AVX2 || fail 'This build requires an AVX2 Intel Mac.'
for dir in models build runs build/tt04 runs/tt04; do
 [[ ! -L "$dir" ]] || fail "Expected a real directory at $dir"
 mkdir -p "$dir"
done
digest(){ shasum -a 256 "$1" | cut -d ' ' -f1; }
cache_model(){
 local name="$1" input="$2" hash="$3" dst="models/$1" tmp
 [[ ! -L "$dst" ]] || return 1
 if [[ ! -f "$dst" ]]; then
  [[ -n "$input" ]] || input="$HOME/Downloads/$name"
  [[ -f "$input" ]] || return 1
  git check-ignore -q "$dst" || return 1
  tmp="$(mktemp models/.tt04.XXXXXX)" || return 1
  if ! cp "$input" "$tmp" || [[ "$(digest "$tmp")" != "$hash" ]]; then rm -f "$tmp"; return 1; fi
  mv -n "$tmp" "$dst" || return 1
  rm -f "$tmp"
 fi
 [[ "$(digest "$dst")" == "$hash" ]] || return 1
 printf '%s' "$dst"
}
tiny="$(cache_model stories15M-q4_0.gguf "${TINY_GGUF:-}" 6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04)" || fail 'Missing or mismatched TinyStories GGUF. See docs/TT04.md.'
smol=''
if [[ "$mode" == all || "$mode" == native ]]; then
 smol="$(cache_model SmolLM2-135M-Instruct-Q4_K_M.gguf "${SMOL_GGUF:-}" 2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d)" || smol=''
fi
(cd native/tt04/baseline && shasum -a 256 -q -c ../ids.sha256)
out="$(mktemp -d runs/tt04/launch.XXXXXX)"
printf 'TT04 | %s\n' "$out"
{
 rustc -Vv
 sysctl -n machdep.cpu.brand_string
 sw_vers -productVersion
 git rev-parse HEAD
 shasum -a 256 src/{blocks,gguf,vision}.rs native/tt04/src/*.rs native/tt04/baseline/*.rs native/tt04/ids.sha256 native/tt04/native.sh scripts/tt04.sh
} > "$out/build.txt"
bin="build/tt04/lab-$(digest "$out/build.txt")"
printf 'mode=%s\n' "$mode" >> "$out/build.txt"
shasum -a 256 "$tiny" ${smol:+"$smol"} >> "$out/build.txt"
if [[ "$mode" != native && ! -x "$bin" ]]; then
 rustc --edition=2021 -C opt-level=3 -C target-cpu=native -C overflow-checks=yes native/tt04/src/main.rs -o "$out/lab"
 mv "$out/lab" "$bin"
fi
{
 if [[ "$mode" != native ]]; then
  "$bin" "$tiny" "$out" "$mode" ${smol:+"$smol"}
  if [[ -e "$out/operator.tsv" ]]; then
   awk -F '\t' 'NR>1 && ($2=="dense" || ($2=="mapped" && $3==2)) {t[$2]+=$6;n[$2]+=$5} END{printf "FFN operator only | dense %.2f vs mapped+2 %.2f us | approximate, excluded from decode\n",t["dense"]/n["dense"]/1000,t["mapped"]/n["mapped"]/1000}' "$out/operator.tsv"
  fi
 fi
 if [[ "$mode" == all || "$mode" == native ]]; then
  if [[ -z "$smol" ]]; then printf 'SmolLM2 skipped | missing or mismatched GGUF\n'; fi
  if [[ "$mode" == native || "${TT04_NATIVE:-1}" != 0 ]]; then
   if ! bash native/tt04/native.sh "$out" "$tiny" "$smol" 2>"$out/native.log"; then
    printf 'Native screen incomplete | see %s/native.log\n' "$out"
    if [[ "$mode" == native ]]; then exit 1; fi
   fi
  else printf 'Native screen disabled\n'; fi
 fi
} | tee "$out/summary.txt"
printf '%s\n' "$out" > "$out/latest"
mv "$out/latest" runs/tt04/latest
TT04_RUNNER
(
 cd "$stage"
 bash -n scripts/tt04.sh
 bash -n native/tt04/native.sh
 (cd native/tt04/baseline && shasum -a 256 -q -c ../ids.sha256)
 rustc --edition=2021 -C target-cpu=native -C overflow-checks=yes --emit=metadata native/tt04/src/main.rs -o check.rmeta
)
for dest in native/tt04 scripts/tt04.sh docs/TT04.md docs/TT03-plan.md evidence/tt04; do
 mv -n "$stage/$dest" "$dest"
done
printf 'TT04 installed | docs/TT04.md | branch %s\n' "$(git branch --show-current)"
bash scripts/tt04.sh
TT04_INSTALL
```

## Subsequent runs

From the Desktop repo, run `bash scripts/tt04.sh review` to see the latest summary or `bash scripts/tt04.sh` for a new run. Read `docs/TT04.md` for timing boundaries, the field controls and the meaning of each output file.
