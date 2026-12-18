//! A single protocol for fresh observations and replayed log files.
use crate::{
    build::{Manifest, Revisions},
    collect::Collector,
    files,
    host::{self, Status},
    model::{
        Backend, Build, CaseId, Environment, Job, Observation, Pair, TrainingCase, TrainingRun,
    },
};
use anyhow::{Context, Result, ensure};
use chrono::{DateTime, Utc};
use clap::Args;
use std::{
    collections::HashSet,
    num::NonZeroUsize,
    path::{Path, PathBuf},
};

#[derive(Args)]
pub struct Selection {
    /// Restrict the suite to one or more named training cases.
    #[arg(long, value_enum, visible_alias = "workload")]
    pub example: Vec<CaseId>,
    /// Identifier for the preloaded dataset snapshot.
    #[arg(long)]
    pub dataset: String,
    /// New results directory.
    #[arg(long)]
    pub out: PathBuf,
}

impl Selection {
    pub fn cases<'a>(&'a self, available: &'a [CaseId]) -> Result<&'a [CaseId]> {
        ensure!(!self.dataset.trim().is_empty(), "empty dataset identifier");
        for (i, example) in self.example.iter().enumerate() {
            ensure!(
                available.contains(example),
                "unsupported case {}",
                example.name()
            );
            ensure!(
                !self.example[..i].contains(example),
                "duplicate example {}",
                example.name()
            );
        }
        Ok(if self.example.is_empty() {
            available
        } else {
            &self.example
        })
    }
}

#[derive(Args)]
pub struct Run {
    #[command(flatten)]
    selection: Selection,
    /// Directory containing a staged manifest and the two sets of binaries.
    #[arg(long)]
    builds: PathBuf,
    #[arg(long, default_value_os_t=std::env::home_dir().unwrap_or_default().join(".cache/burn-dataset"))]
    data_dir: PathBuf,
    /// Sustained launches per workload and build.
    #[arg(long, default_value = "3")]
    runs: NonZeroUsize,
    /// Reverse the alternating build order.
    #[arg(long)]
    candidate_first: bool,
}

#[derive(Args)]
pub struct Replay {
    #[command(flatten)]
    selection: Selection,
    #[command(flatten)]
    revisions: Revisions,
    #[arg(long)]
    logs: PathBuf,
    #[arg(long, default_value = "baseline")]
    baseline_label: String,
    #[arg(long, default_value = "candidate")]
    candidate_label: String,
    #[arg(long, default_value = "1")]
    runs: NonZeroUsize,
    #[arg(long)]
    hardware: String,
    #[arg(long)]
    driver: String,
    #[arg(long)]
    toolchain: String,
    /// Timestamp of the original collection with a UTC offset.
    #[arg(long)]
    recorded_at: DateTime<Utc>,
}

pub struct Live<'a> {
    pub plan: Option<&'a crate::build::Plan>,
    pub binaries: &'a Path,
    pub dataset: &'a Path,
    pub pci_id: &'a str,
}

pub struct Suite<'a> {
    pub backend: Backend,
    pub environment: Environment,
    pub logs: PathBuf,
    pub runs: NonZeroUsize,
    pub live: Option<Live<'a>>,
}

impl Run {
    pub fn run(&self) -> Result<()> {
        let dir = self.builds.canonicalize()?;
        let manifest: Manifest = files::read(&dir.join("manifest.json"))?;
        let available = manifest.plan.suite.cases();
        let examples = self.selection.cases(&available)?;
        manifest.verify(&dir, examples)?;
        let out = &self.selection.out;
        files::new_dir(out)?;
        let before = Status::start(out)?;
        files::write(&out.join("manifest.json"), &manifest)?;
        let gpu = &before.gpu;
        let suite = Suite {
            backend: manifest.plan.backend,
            environment: before.environment(&manifest.rustc, &self.selection.dataset)?,
            logs: out.canonicalize()?.join("logs"),
            runs: self.runs,
            live: Some(Live {
                plan: Some(&manifest.plan),
                binaries: &dir,
                dataset: &self.data_dir,
                pci_id: &gpu.pci_id,
            }),
        };
        let pair = suite.measure(
            &manifest.plan.builds,
            examples,
            self.candidate_first,
            Pair {
                baseline: "baseline",
                candidate: "candidate",
            },
        )?;
        let recorded_at = Utc::now();
        before.finish(out)?;
        save(out, pair, recorded_at)
    }
}

impl Replay {
    pub fn replay(&self) -> Result<()> {
        let examples = self.selection.cases(&CaseId::ALL)?;
        ensure!(
            self.baseline_label != self.candidate_label,
            "expected distinct log labels"
        );
        for label in [&self.baseline_label, &self.candidate_label] {
            ensure!(
                !label.trim().is_empty() && !label.contains('/'),
                "invalid log label"
            );
        }
        let suite = Suite {
            backend: self.revisions.target.backend,
            environment: Environment {
                hardware_id: self.hardware.clone(),
                driver: self.driver.clone(),
                toolchain: self.toolchain.clone(),
                precision: "f32-default",
                dataset: self.selection.dataset.clone(),
            },
            logs: self.logs.clone(),
            runs: self.runs,
            live: None,
        };
        let builds = self.revisions.resolve()?;
        let pair = suite.measure(
            &builds,
            examples,
            false,
            Pair {
                baseline: &self.baseline_label,
                candidate: &self.candidate_label,
            },
        )?;
        files::new_dir(&self.selection.out)?;
        save(&self.selection.out, pair, self.recorded_at)
    }
}

fn save(out: &Path, pair: Pair<TrainingRun<'_>>, recorded_at: DateTime<Utc>) -> Result<()> {
    let job = Job::from_runs(&pair, recorded_at)?;
    files::write(&out.join("baseline.json"), &pair.baseline)?;
    files::write(&out.join("candidate.json"), &pair.candidate)?;
    files::write(&out.join("job.json"), &job)
}

impl Suite<'_> {
    fn measure<'a>(
        &'a self,
        builds: &'a Pair<Build>,
        examples: &[CaseId],
        candidate_first: bool,
        labels: Pair<&str>,
    ) -> Result<Pair<TrainingRun<'a>>> {
        let env = &self.environment;
        ensure!(
            [&env.hardware_id, &env.driver, &env.toolchain]
                .iter()
                .all(|s| !s.trim().is_empty()),
            "missing environment metadata"
        );
        let mut pair = Pair {
            baseline: TrainingRun {
                environment: env,
                build: &builds.baseline,
                cases: Vec::new(),
            },
            candidate: TrainingRun {
                environment: env,
                build: &builds.candidate,
                cases: Vec::new(),
            },
        };
        let mut states = HashSet::new();
        for (index, &example) in examples.iter().enumerate() {
            let mut sides = [
                ("baseline", labels.baseline, &mut pair.baseline),
                ("candidate", labels.candidate, &mut pair.candidate),
            ];
            if self.live.is_some() && (candidate_first != (index % 2 == 1)) {
                sides.reverse();
            }
            for (side, label, run) in sides {
                let case = self.case(example, label)?;
                ensure!(
                    states.insert(case.cold.state.clone()),
                    "cache shared between builds or workloads"
                );
                println!(
                    "{} {side}: {:.1} {}/s, cold {:.2}s, restart {:.2}s",
                    example.name(),
                    case.median_per_s(),
                    case.protocol.unit,
                    case.cold.points[0].0,
                    case.restart.points[0].0
                );
                run.cases.push(case);
            }
        }
        Ok(pair)
    }

    pub fn case(&self, example: CaseId, label: &str) -> Result<TrainingCase> {
        let protocol = example.protocol();
        let backend = self.backend;
        let prefix = format!("{backend}-{}-{label}", example.name());
        let collector = self
            .live
            .as_ref()
            .map(|live| {
                Collector::new(
                    live.binaries.join(label).join(example.name()),
                    live.dataset,
                    live.plan.map(|p| p.source(example)).unwrap_or_default(),
                )
            })
            .transpose()?;
        let window = |phase: &str, repeat: usize, batches: usize| -> Result<Observation> {
            let parent = if repeat == 1 {
                self.logs.clone()
            } else {
                self.logs.join(format!("repeat-{repeat}"))
            };
            let tag = format!("{prefix}-{phase}");
            let dir = parent.join(&tag);
            let row = match &collector {
                Some(runner) => runner
                    .collect(&dir, backend, example, phase, batches)
                    .with_context(|| dir.display().to_string())?,
                None => files::read(&dir.join("result.json"))?,
            };
            ensure!(
                row.tag == tag
                    && row.phase == phase
                    && row.runtime == backend
                    && row.name == example,
                "unexpected observation for {tag}"
            );
            row.window
                .validate(batches, protocol)
                .with_context(|| dir.display().to_string())?;
            host::check_device(
                &row.cache,
                backend,
                &self.environment.hardware_id,
                self.live.as_ref().map(|live| live.pci_id),
            )?;
            Ok(row)
        };
        let cold = window("cold", 1, protocol.startup_batches)?;
        let warm = |phase, repeat, batches| {
            let row = window(phase, repeat, batches)?;
            ensure!(
                row.source == cold.source,
                "different workload sources for {prefix}"
            );
            Ok::<_, anyhow::Error>(row.window)
        };
        let restart = warm("warm", 1, protocol.startup_batches)?;
        ensure!(
            restart.state == cold.window.state,
            "restart did not reuse cold cache for {prefix}"
        );
        let mut sustained = Vec::new();
        for repeat in 1..=self.runs.get() {
            let run = warm("long", repeat, protocol.measured_batches)?;
            ensure!(
                run.state == cold.window.state,
                "sustained run did not reuse cold cache for {prefix}"
            );
            sustained.push(run);
        }
        Ok(TrainingCase {
            backend,
            example,
            protocol,
            tuning_families: cold.tuning_families(),
            source: cold.source,
            cold: cold.window,
            restart,
            sustained,
        })
    }
}
