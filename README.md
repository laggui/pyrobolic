# Pyrobolic

Measure the startup and training performance of real Burn examples across two Git revisions.
Pyrobolic builds and runs the examples and exports a compact file for comparing measurements across builds.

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
`/usr/share/vulkan/icd.d/nvidia_icd.json`. The Vulkan build also enables Burn's CUDA feature
to reproduce the joint feature set used in the original investigation.

## Compare two builds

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
  lockfile and checks the example layout without compiling. Working tree edits are excluded.
- **Build** exports each commit into a disposable directory, builds the three examples
  together with `cargo build --release --locked` and records the command, source edits,
  revisions, Rust version and binary hashes. MNIST and AG News write under each process's
  own working directory instead of the shared paths in `/tmp`. For CUDA add
  `--backend cuda` to plan and build, and use another output directory. The CUDA copy
  of Guide also changes its hardcoded WGPU device to CUDA.
- **Run** checks the hashes and launches each staged example. Pass `--example guide`,
  `--example mnist` or `--example ag-news` to narrow the suite. The dataset argument is
  a user-supplied snapshot label. Use it consistently with identical, preloaded inputs
  and tokenizer files. The dataset cache defaults to `~/.cache/burn-dataset` and can be
  overridden with `--data-dir`. Use a new output directory for every job.

## Measurements

| Example | Batch size | Cold and restart batches each | Sustained batches | Unit |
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
Each job records `schema_version` (currently `1`), `recorded_at`, the shared `environment`,
the `baseline` and `candidate` build revisions, and a list of `cases`.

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
```

Tests exercise the CLI with simulated training processes and temporary SQLite databases.
They run without a GPU, a dataset or a Burn clone.
