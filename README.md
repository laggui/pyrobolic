# Pyrobolic

Pyrobolic runs two kinds of checks for Burn.

- **Workloads** compare training performance across two revisions. Pyrobolic owns
  the training programs and builds identical sources against each revision.
- **Workflows** check what a user experiences. The `examples` workflow exercises
  the training examples shipped in one Burn revision and reports failures and timings.

## Build the CLI

Pyrobolic is a standalone Rust binary for Linux. Build it with stable Rust, Cargo
and a C compiler for bundled SQLite. The commands below use the local binary.

```sh
cargo build --release --locked
export PATH="$PWD/target/release:$PATH"
pyrobolic --help
```

Planning and replay require Git and a local Burn clone. The training suite targets
Burn 0.22.1 and 0.23 with one NVIDIA GPU, the CUDA build toolchain, the NVIDIA
driver and `nvidia-smi`. Vulkan is the default and requires
`/usr/share/vulkan/icd.d/nvidia_icd.json`. The controlled workloads enable the selected GPU backend.
The full example suite also enables Burn’s CUDA feature on Vulkan to preserve the
feature set used in the original investigation.

## Compare two builds with fixed workloads

Run from this directory. The example below compares 0.22.1 with the merge of Burn #6920,
which also contains #6908. Use `--repo PATH` for a Burn clone outside `~/workspace/burn`.
Both revisions must already be available locally. Use trusted source revisions.

```sh
pyrobolic status
pyrobolic plan --baseline v0.22.1 --candidate 14bd5bb81
pyrobolic build --baseline v0.22.1 --candidate 14bd5bb81 --out builds/vulkan
pyrobolic run --builds builds/vulkan --dataset burn-qa-20261216 --out results/vulkan-01
```

- **Status** samples GPU activity, temperature, CPU load, CPU contention and free space.
  Use an idle machine on AC power. Check disk space on the build volume before building.
  One previous release target alone occupied 5.2 GiB. Allow additional space for the
  source export, staged binaries and legacy compiler logs. The runner never frees space
  by deleting existing builds or results.
- **Plan** resolves Git revisions, reads the exact CubeCL and CubeK versions from each
  lockfile and lists the workload identities. Working tree edits are excluded.
- **Build** exports each commit to a disposable directory and adds the embedded
  [workload package](workloads/) as a workspace member. Only that local package is
  appended to the temporary lockfile. Each build uses its own locked dependencies.
  The manifest records the release build command, Rust version, revisions, source
  identities and binary hashes. Add `--backend cuda` to plan and build for CUDA.
- **Run** reads the suite from the manifest and checks the hashes before starting.
  Use `--workload guide`, `--workload mnist` or `--workload ag-news` to narrow the run.
  Rebuild after changing workload sources.

For both kinds of checks, `--dataset` is a user-supplied snapshot label. Preload the
same dataset and tokenizer files for every run. The dataset cache defaults to
`~/.cache/burn-dataset` and can be overridden with `--data-dir`. Use a new output
directory for every job.

## Check the Burn examples

Run this before a release to check compilation, first-batch latency, cache reuse,
training progress and finite losses on a single commit.

```sh
pyrobolic workflow examples --revision 14bd5bb81 --backend vulkan \
  --dataset burn-qa-20261216 --out results/qa-01
```

By default the workflow builds Guide, MNIST and AG News together. Repeat
`--example NAME` to build and exercise a subset. Each example gets a cold launch,
a restart and one sustained sample. Use `--runs N` for more samples. The runner
reads Burn's normal console progress. It stops at the batch caps below, before
validation, checkpoint completion or inference.

The workflow records the build command, export and build time, applied edits and
per-example outcomes in `qa.json`. Training failures leave the remaining examples
eligible to run. A failed build stops the suite. Either failure exits nonzero.
Keep the report and logs locally for diagnosis.

For a paired comparison of each revision's own examples, add `--suite examples`
to `plan` and `build`. Use `run` with the resulting manifest. Both example paths
redirect MNIST and AG News artifacts to isolated directories and adapt Guide's
hardcoded device for CUDA. Changes to the upstream examples can affect these results.

## Measurements

| Training case | Batch size | Cold and restart batches each | Sustained batches | Unit |
| --- | ---: | ---: | ---: | --- |
| Guide | 64 | 60 | 180 | images/s |
| MNIST | 256 | 60 | 110 | images/s |
| AG News | 32 | 25 | 75 | articles/s |

Each build and workload gets its own fresh CubeCL environment and driver caches.
The first process measures cold start. The second measures restart with the same caches.
By default three more processes reuse those caches to measure sustained throughput.
Change that count with `--runs N`. The order in which the two builds run alternates by workload. Repeat the job with
`--candidate-first` and a new output path to reverse the order and sample new tune decisions.

Startup ends at the first positive training progress event. Throughput is the change in
items divided by elapsed wall time from batch 10 to the last measured batch. The console
shows the median over the sustained processes. Progress can lag GPU execution. These
measurements capture application behavior, including logging, and do not establish model
convergence. Build time is excluded.

Each process is stopped at the batch cap and has a five-minute timeout. Pyrobolic checks
progress, finite logged losses, cache identity and CubeCL's runtime and GPU probe. A
Vulkan probe must report SPIR-V and the expected PCI vendor and device IDs. Missing
or ambiguous device evidence fails collection. Expect up to one loss entry still in
flight at shutdown. Per-window logs keep timestamped progress, tuning lines and cache
namespace counts. Large raw experiment logs are discarded after extracting tuning lines.

## Results

Share `job.json` for comparisons. Both `run` and `replay` write the same versioned format.
Each job records `recorded_at`, the shared `environment`, the `baseline` and
`candidate` build revisions, and a list of `cases`.

- Schema 2 identifies each controlled workload by name, version and SHA-256 of its
  sources and shared files. Only compare matching versions and full hashes.
- Schema 1 identifies paired example QA. Older manifests and observations without
  source metadata also describe Burn examples. Replay preserves the recorded source.

A job cannot mix these sources. Single-revision `qa.json` reports are separate.

Each case records the example, backend, unit, batch size, startup and measured batch counts,
and `warmup_batches`. It pairs two measurements under `baseline` and `candidate`.

| Field | Meaning |
|---|---|
| `cache_id` | Cache identity shared by this side's windows |
| `cold_s`, `restart_s` | Seconds to the first batch with fresh and reused caches |
| `samples_per_s` | One post-warmup throughput rate per repeat, in launch order |
| `cold_tunes`, `warm_tunes` | Tuning events on the first launch and across all subsequent launches |
| `tuning_families` | Cold cache namespaces when available, otherwise `null` |

Keep `baseline.json`, `candidate.json` and the log directory locally for diagnosis and replay.
The two run files contain all batch observations, exits and loss checks. Older consumers that
read these fields from `job.json` can read the corresponding run file directly.
Host snapshots contain the GPU UUID and stay separate. Pyrobolic never uploads measurements.

## Replay and tests

Replay the archived, unpatched 0.23 prerelease comparison without a GPU. Set `LOGS`
to the directory containing `vulkan-guide-0221-cold/result.json` and its sibling windows.
Use the actual archived build, host and timestamp. Replay reads the original observations
and requires device evidence for every window. It resolves dependency revisions from
the two supplied Git commits. Use these flags only for builds with unmodified lockfiles. For a Pyrobolic collection use its
`logs/` directory, omit the label overrides and supply the original `--runs` count.

```sh
pyrobolic replay --baseline v0.22.1 --candidate e967b0bb0 \
  --baseline-label 0221 --candidate-label 023 --logs "$LOGS" \
  --hardware 1x-nvidia-rtx-4050-laptop --driver 580.196.11 --toolchain rust-1.100.0 \
  --dataset burn-qa-20261216 --recorded-at 2026-12-16T13:49:07Z --out results/replay
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
cargo fmt --check
rustfmt --edition 2024 --check workloads/build.rs workloads/*/main.rs
```

Tests exercise the CLI with simulated training processes and temporary SQLite databases.
They run without a GPU, a dataset or a Burn clone.
