//! QA uses the training examples from the selected Burn commit.
use crate::{
    build::{Edits, SuiteKind, Target},
    files,
    host::Status,
    model::{Backend, CaseId, TrainingCase},
    suite::{Live, Selection, Suite},
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{num::NonZeroUsize, path::PathBuf, time::Instant};

// Only cases with a corresponding upstream training command belong in QA.
const TARGETS: [(CaseId, &str, &str); 3] = [
    (CaseId::Guide, "guide", "train"),
    (CaseId::Mnist, "mnist", "examples/mnist"),
    (
        CaseId::AgNews,
        "text-classification",
        "examples/ag-news-train",
    ),
];

pub fn ids() -> [CaseId; TARGETS.len()] {
    TARGETS.map(|(id, _, _)| id)
}

pub fn edits(backend: Backend, selected: &[CaseId]) -> Edits {
    let mut changes = Edits::new();
    if selected.contains(&CaseId::Mnist) {
        changes.insert(
            "examples/mnist/src/training.rs".into(),
            (
                r#""/tmp/burn-example-mnist""#.into(),
                r#""artifacts""#.into(),
            ),
        );
    }
    if selected.contains(&CaseId::AgNews) {
        changes.insert(
            "examples/text-classification/examples/ag-news-train.rs".into(),
            (
                r#""/tmp/text-classification-ag-news""#.into(),
                r#""artifacts""#.into(),
            ),
        );
    }
    if selected.contains(&CaseId::Guide) && backend == Backend::Cuda {
        changes.insert(
            "examples/guide/src/bin/train.rs".into(),
            (
                "Device::wgpu(Default::default())".into(),
                "Device::cuda(burn::tensor::DeviceIndex::Default)".into(),
            ),
        );
    }
    changes
}

pub fn cargo_args(backend: Backend, selected: &[CaseId]) -> Vec<String> {
    let mut cmd = [
        "cargo",
        "build",
        "--release",
        "--locked",
        "--target-dir",
        "target",
    ]
    .map(str::to_owned)
    .to_vec();
    let mut features = Vec::new();
    for (example, package, path) in TARGETS {
        if !selected.contains(&example) {
            continue;
        }
        let (kind, name) = match path.strip_prefix("examples/") {
            Some(name) => ("--example", name),
            None => ("--bin", path),
        };
        cmd.extend(["-p", package, kind, name].map(str::to_owned));
        if example == CaseId::Guide {
            // The guide has no cuda feature. Enable it on Burn itself.
            if backend == Backend::Cuda || selected.len() == TARGETS.len() {
                cmd.extend(["-p", "burn"].map(str::to_owned));
                features.push("burn/cuda".to_owned());
            }
            features.push("guide/vulkan".to_owned());
        } else {
            features.push(format!("{package}/{backend}"));
        }
    }
    cmd.extend(["--features".into(), features.join(",")]);
    cmd
}

pub fn binary(example: CaseId) -> Result<&'static str> {
    TARGETS
        .iter()
        .find(|(id, _, _)| *id == example)
        .map(|(_, _, path)| *path)
        .with_context(|| format!("missing Burn example for {}", example.name()))
}

#[derive(clap::Args)]
pub struct Check {
    #[command(flatten)]
    target: Target,
    /// Commit or tag of the Burn examples to exercise.
    #[arg(long)]
    revision: String,
    #[command(flatten)]
    selection: Selection,
    #[arg(long, default_value_os_t=std::env::home_dir().unwrap_or_default().join(".cache/burn-dataset"))]
    data_dir: PathBuf,
    /// Throughput samples per example. One is enough for a smoke check.
    #[arg(long, default_value = "1")]
    runs: NonZeroUsize,
}

#[derive(Serialize)]
#[serde(tag = "status", rename_all = "lowercase")]
enum Outcome {
    Passed {
        example: CaseId,
        cold_s: f64,
        restart_s: f64,
        median_per_s: f64,
        unit: &'static str,
        cold_tunes: usize,
        warm_tunes: usize,
    },
    Failed {
        example: CaseId,
        error: String,
    },
}

impl Outcome {
    fn passed(case: TrainingCase) -> Result<Self> {
        let m = case.measurement()?;
        Ok(Self::Passed {
            example: case.example,
            cold_s: m.cold_s,
            restart_s: m.restart_s,
            median_per_s: case.median_per_s(),
            unit: case.protocol.unit,
            cold_tunes: m.cold_tunes,
            warm_tunes: m.warm_tunes,
        })
    }
}

impl Check {
    pub fn run(&self) -> Result<()> {
        let available = ids();
        let selected = self.selection.cases(&available)?;
        let build = self.target.resolve_ref(&self.revision)?;
        let backend = self.target.backend;
        let out = &self.selection.out;
        files::new_dir(out)?;
        let tmp = tempfile::tempdir_in(out)?;
        let start = Instant::now();
        let source_edits = edits(backend, selected);
        let command = cargo_args(backend, selected);
        let compilation = self.target.compile(
            &build,
            tmp.path(),
            SuiteKind::Examples,
            &source_edits,
            &command,
        );
        let mut report = serde_json::json!({
            "workflow": "examples",
            "build": build, "backend": backend, "command": command,
            "source_edits": source_edits, "build_s": start.elapsed().as_secs_f64(),
            "runs": self.runs, "examples": selected,
        });
        let result =
            compilation.and_then(|rustc| self.measure(tmp.path(), &rustc, selected, &mut report));
        report["recorded_at"] = chrono::Utc::now().to_rfc3339().into();
        if let Err(error) = &result {
            report["error"] = format!("{error:#}").into();
        }
        files::write(&out.join("qa.json"), &report)?;
        result.with_context(|| format!("example QA failed, see {}", out.join("qa.json").display()))
    }

    fn measure(
        &self,
        tree: &std::path::Path,
        rustc: &str,
        selected: &[CaseId],
        report: &mut serde_json::Value,
    ) -> Result<()> {
        let dir = self.selection.out.canonicalize()?;
        let binaries = tree.canonicalize()?;
        let bin = binaries.join("qa");
        std::fs::create_dir(&bin)?;
        for &example in selected {
            std::fs::rename(
                binaries.join("target/release").join(binary(example)?),
                bin.join(example.name()),
            )?;
        }
        let before = Status::start(&dir)?;
        let suite = Suite {
            backend: self.target.backend,
            environment: before.environment(rustc, &self.selection.dataset)?,
            logs: dir.join("logs"),
            runs: self.runs,
            live: Some(Live {
                plan: None,
                binaries: &binaries,
                dataset: &self.data_dir,
                pci_id: &before.gpu.pci_id,
            }),
        };
        let mut results = Vec::new();
        for &example in selected {
            let outcome = suite
                .case(example, "qa")
                .and_then(Outcome::passed)
                .unwrap_or_else(|e| Outcome::Failed {
                    example,
                    error: format!("{e:#}"),
                });
            println!("{}", serde_json::to_string(&outcome)?);
            results.push(outcome);
        }
        report["environment"] = serde_json::to_value(&suite.environment)?;
        report["results"] = serde_json::to_value(&results)?;
        before.finish(&dir)?;
        ensure!(
            results.iter().all(|r| matches!(r, Outcome::Passed { .. })),
            "one or more training examples failed"
        );
        Ok(())
    }
}
