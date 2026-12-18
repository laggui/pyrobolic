# Training workloads

These programs start from [Burn v0.22.1](https://github.com/tracel-ai/burn/tree/907ab111a02c2dea47bc41633754f095c6b2220e/examples)
under the [MIT license](LICENSE-MIT). They evolve independently of the examples.

| Workload | Version | Training program |
| --- | --- | --- |
| Guide | 1 | MNIST convolutional classifier, Adam, batch size 64 |
| MNIST | 1 | Augmented digits, AdamW, batch size 256 |
| AG News | 1 | Four-layer transformer encoder, 256 tokens, Adam, batch size 32 |

Both sides use seed 42 for the device and data sampling. MNIST derives augmentation
randomness from the sample index. The shared progress reporter emits the number
of processed items for each batch. The build script adapts the reporter to Burn's
progress API. Different dependency versions, hardware and scheduling can still
affect training. The runner does not promise bitwise reproducibility.

## Maintaining a workload

Use the runner's build command from the repository root. This package inherits
dependencies from the selected Burn workspace. It builds in a temporary export
and requires Burn's workspace layout and a locked rand 0.10 dependency.

- Keep program logic, model settings and preprocessing here. Register each binary
  in `Cargo.toml`, its case and measurement protocol in `src/model.rs` at the repo
  root, and its version and embedded files in `src/workloads.rs`.
- Bump the workload version for intentional changes to the experiment. The runner
  also hashes all registered source files, including the shared package manifest,
  build script, device setup and progress reporter. A changed hash starts a new
  comparison history, including for changes to shared files.
- Check both revisions and backends. A custom workload needs no matching Burn
  example. Only register actual upstream examples in `src/workflows/examples.rs`.
