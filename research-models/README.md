# TensorTot saved research model recipes

These are individually frozen deterministic *draft decoder recipes*, not
separate GGUF checkpoints or independently verified faithful LLMs. The
TT24 and TT25 engines share the pinned TinyStories 15M checkpoint and
the TT21 training corpus. A recipe selects a particular ranking algorithm,
candidate width, contextual support, score mix and (for TT25) local
field mutations. Its compiled tables are rebuilt from the pinned inputs
when run. No search is needed to reproduce a particular recipe.

The named profiles in profiles/ are the important early and recent models.
registry.tsv lists every retained high-range measurement from the archived
TT24 screen (486), TT25 pilot (424) and the completed local TT25 frontier
(2,328). It contains 3,238 observations, including repeated configurations
measured in different sessions. Each record has a unique name, full recipe,
parent where applicable, audit counts, independent generation rate, measured
Dense baseline, ratio and source evidence. Don't pool these rates across
sessions. All archived profiles are approximate and none matched a full
reply on their 15-start screen.

## Usage

From the repository root:

```bash
bash scripts/tt-models.sh list
bash scripts/tt-models.sh run tt25-suffix-gradient
bash scripts/tt-models.sh run tt24-wave-route-record
bash scripts/tt-models.sh run tt25-frontier-gradient-wide full
```

The default stress suite reproduces the original 15-start screen. Optional
full mode evaluates 160 starts, including the TT24 holdouts, with the same
frozen recipe. It is a fresh measurement, not a replay of saved answers.
The runner produces per-reply IDs, timing rows and compiler/checkpoint
provenance in runs/model-catalog/. The TT24 runner uses the original
TT24 trial method; TT25 uses its original benchmark then writes an
additional untimed reply trace. Both are batch-one autonomous generation.
Requirements are the pinned GGUF, Intel macOS with AVX2/FMA, Rust, Bash
and the existing frozen TT21 teacher cache (rebuilt automatically if absent).
See native/tt24/README.md and native/tt25/README.md.

```bash
bash scripts/tt-models.sh export frontier-v1
bash scripts/tt-models.sh list all
```

Export creates a small TSV file per archived measurement, each named
highlight, and each accepted 600x+ record in the specified local TT25
session if present. It writes to runs/model-catalog/export-frontier-v1
by default; specify a third argument for another destination. These
generated files can be passed directly to the run command. The Git-tracked
registry and named profiles are already sufficient to run all archived
recipes without exporting. Exporting does not overwrite the live search
or automatically commit thousands of generated files.

```bash
bash scripts/tt-models.sh run runs/model-catalog/export-frontier-v1/tt25-suffix-gradient.tsv
bash scripts/tt-models-build.sh
bash scripts/verify-model-catalog.sh
```

The build script deterministically rebuilds the archived registry and
named profiles from the frozen evidence files. The verifier checks
the hashes and regenerates them in temporary storage for exact comparison.

## Recipe ID

TT24: f (family), w (shortlist width per row), n (minimum support),
b (winner/soft mixture), r (repair, always 0 here).
TT25 adds a (base weight), c (context weight), t (support weighting),
g (signed learned gradient gain adjustment), e (extra feature).
See native/tt24/engine.rs and native/tt25/frontier.rs for the actual
scoring rules. These configurations share code intentionally; duplicating
the transformer, field fitting or GGUF for each profile would serve no
reproducibility purpose.

## Evidence interpretation

Hits and coverage are measured on reference histories, while complete
replies are independently generated. High draft speed is not useful
teacher-equivalent throughput unless sequence identity is maintained.
For the fastest raw profile, the candidate loop generally emits
divergent tokens. Exact models documented in the root README remain
the faithful baseline. No 600x faithful model has been established.

## Standalone reproduction evidence

The standalone runner was exercised on both engine families. The archived
TT24 wave-route recipe reproduced 476/1,264 hits, 761/1,264 coverage and
0/15 replies at 6,020,964 draft IDs/s. The TT25 suffix-gradient recipe
reproduced 581/1,264 hits, 914/1,264 coverage and 0/15 replies at
1,942,685 draft IDs/s. Absolute timing varied; the audit counts matched.
The raw model outputs and digests are in evidence/model-catalog/.
