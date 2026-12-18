//! Measurement protocol shared by the runner, archived results and the JSON export.
use anyhow::{Result, ensure};
use chrono::{DateTime, Utc};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    Vulkan,
    Cuda,
}

impl fmt::Display for Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Vulkan => "vulkan",
            Self::Cuda => "cuda",
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CaseId {
    Guide,
    Mnist,
    AgNews,
}

impl CaseId {
    pub const ALL: [Self; 3] = [Self::Guide, Self::Mnist, Self::AgNews];

    pub fn name(self) -> &'static str {
        match self {
            Self::Guide => "guide",
            Self::Mnist => "mnist",
            Self::AgNews => "ag-news",
        }
    }

    pub fn protocol(self) -> Protocol {
        match self {
            Self::Guide => Protocol {
                unit: "images",
                batch_size: 64,
                startup_batches: 60,
                measured_batches: 180,
            },
            Self::Mnist => Protocol {
                unit: "images",
                batch_size: 256,
                startup_batches: 60,
                measured_batches: 110,
            },
            Self::AgNews => Protocol {
                unit: "articles",
                batch_size: 32,
                startup_batches: 25,
                measured_batches: 75,
            },
        }
    }
}

#[derive(Clone, Copy, Serialize)]
pub struct Protocol {
    pub unit: &'static str,
    pub batch_size: usize,
    pub startup_batches: usize,
    pub measured_batches: usize,
}

#[derive(Serialize, Deserialize)]
pub struct Pair<T> {
    pub baseline: T,
    pub candidate: T,
}

#[derive(Serialize, Deserialize)]
pub struct Build {
    pub burn: String,
    pub cubecl: String,
    pub cubek: String,
}

#[derive(Serialize)]
pub struct Environment {
    pub hardware_id: String,
    pub driver: String,
    pub toolchain: String,
    pub dataset: String,
    pub precision: &'static str,
}

#[derive(Serialize)]
pub struct TrainingRun<'a> {
    pub environment: &'a Environment,
    pub build: &'a Build,
    pub cases: Vec<TrainingCase>,
}

/// Origin of the training program, independent of the Burn revision under test.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum Source {
    #[default]
    BurnExample,
    Workload {
        version: u32,
        source_hash: String,
    },
}

impl Source {
    fn schema_version(&self) -> u8 {
        match self {
            Self::BurnExample => 1,
            Self::Workload { .. } => 2,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if let Self::Workload {
            version,
            source_hash,
        } = self
        {
            ensure!(
                *version > 0
                    && source_hash.len() == 64
                    && source_hash.bytes().all(|b| b.is_ascii_hexdigit()),
                "invalid workload identity"
            );
        }
        Ok(())
    }
}

#[derive(Serialize)]
pub struct TrainingCase {
    pub source: Source,
    pub backend: Backend,
    pub example: CaseId,
    #[serde(flatten)]
    pub protocol: Protocol,
    pub tuning_families: Option<BTreeSet<String>>,
    pub cold: Window,
    pub restart: Window,
    pub sustained: Vec<Window>,
}

const WARMUP_BATCHES: usize = 10;

/// Only the paired summary is shared. Individual runs and observation logs stay local.
#[derive(Serialize)]
pub struct Job<'a> {
    pub schema_version: u8,
    pub recorded_at: DateTime<Utc>,
    pub environment: &'a Environment,
    pub baseline: &'a Build,
    pub candidate: &'a Build,
    pub cases: Vec<PairedCase<'a>>,
}

#[derive(Serialize)]
pub struct PairedCase<'a> {
    pub source: &'a Source,
    pub backend: Backend,
    pub example: CaseId,
    #[serde(flatten)]
    pub protocol: Protocol,
    pub warmup_batches: usize,
    #[serde(flatten)]
    pub measurements: Pair<Measurement<'a>>,
}

#[derive(Serialize)]
pub struct Measurement<'a> {
    pub cache_id: &'a str,
    pub cold_s: f64,
    pub restart_s: f64,
    pub samples_per_s: Vec<f64>,
    pub cold_tunes: usize,
    pub warm_tunes: usize,
    pub tuning_families: Option<&'a BTreeSet<String>>,
}

impl<'a> Job<'a> {
    /// The suite collects both sides in the same workload order, even when it alternates launches.
    pub fn from_runs(pair: &'a Pair<TrainingRun<'_>>, recorded_at: DateTime<Utc>) -> Result<Self> {
        let before = &pair.baseline;
        let after = &pair.candidate;
        ensure!(before.cases.len() == after.cases.len(), "incomplete suite");
        let first = before
            .cases
            .first()
            .ok_or_else(|| anyhow::anyhow!("empty suite"))?;
        let schema_version = first.source.schema_version();
        let mut cases = Vec::with_capacity(before.cases.len());
        for (base, next) in before.cases.iter().zip(&after.cases) {
            ensure!(
                base.example == next.example
                    && base.backend == next.backend
                    && base.sustained.len() == next.sustained.len(),
                "mismatched workloads"
            );
            ensure!(
                base.source == next.source,
                "different workload sources for {}",
                base.example.name()
            );
            ensure!(
                base.source.schema_version() == schema_version,
                "cannot mix controlled workloads and example QA in a job"
            );
            base.source.validate()?;
            cases.push(PairedCase {
                source: &base.source,
                backend: base.backend,
                example: base.example,
                protocol: base.protocol,
                warmup_batches: WARMUP_BATCHES,
                measurements: Pair {
                    baseline: base.measurement()?,
                    candidate: next.measurement()?,
                },
            });
        }
        Ok(Self {
            schema_version,
            recorded_at,
            environment: before.environment,
            baseline: before.build,
            candidate: after.build,
            cases,
        })
    }
}

impl TrainingCase {
    pub fn measurement(&self) -> Result<Measurement<'_>> {
        let samples_per_s: Vec<_> = self.sustained.iter().map(Window::rate_per_s).collect();
        ensure!(
            samples_per_s.iter().all(|x| x.is_finite() && *x > 0.),
            "invalid throughput"
        );
        let warm_tunes = self
            .sustained
            .iter()
            .try_fold(self.restart.tuning, |total, run| {
                total.checked_add(run.tuning)
            })
            .ok_or_else(|| anyhow::anyhow!("tuning count overflow"))?;
        Ok(Measurement {
            cache_id: &self.cold.state,
            cold_s: self.cold.points[0].0,
            restart_s: self.restart.points[0].0,
            samples_per_s,
            cold_tunes: self.cold.tuning,
            warm_tunes,
            tuning_families: self.tuning_families.as_ref(),
        })
    }
}

impl TrainingCase {
    /// Called with a nonempty set of validated sustained windows.
    pub fn median_per_s(&self) -> f64 {
        let mut rates: Vec<_> = self.sustained.iter().map(Window::rate_per_s).collect();
        rates.sort_unstable_by(f64::total_cmp);
        rates[(rates.len() - 1) / 2].midpoint(rates[rates.len() / 2])
    }
}

#[derive(Serialize, Deserialize)]
pub struct Window {
    pub state: String,
    pub exit: i32,
    pub finite: bool,
    pub loss_count: usize,
    pub tuning: usize,
    /// Monotonic seconds from launch and cumulative items at each progress event.
    pub points: Vec<(f64, usize)>,
}

impl Window {
    pub fn validate(&self, batches: usize, protocol: Protocol) -> Result<()> {
        ensure!(
            matches!(self.exit, 0 | -15),
            "unexpected exit {}",
            self.exit
        );
        // Burn's asynchronous logger can be one batch behind at termination.
        ensure!(
            self.finite && (batches - 1..=batches).contains(&self.loss_count),
            "invalid training losses"
        );
        ensure!(!self.state.is_empty(), "missing cache identity");
        ensure!(
            self.points.len() == batches,
            "expected {batches} batches, got {}",
            self.points.len()
        );
        let mut last = 0.;
        for (i, &(time, count)) in self.points.iter().enumerate() {
            let batch = i + 1;
            ensure!(
                time.is_finite() && time > last && count == batch * protocol.batch_size,
                "invalid batch {batch}"
            );
            last = time;
        }
        Ok(())
    }
}

impl Window {
    /// A validated sustained window extends past the warmup boundary.
    fn rate_per_s(&self) -> f64 {
        let (start, first) = self.points[WARMUP_BATCHES - 1];
        let (end, last) = self.points[self.points.len() - 1];
        (last - first) as f64 / (end - start)
    }
}

pub type Cache = BTreeMap<String, u32>;

/// Additional evidence retained in the local logs, outside the exported job.
#[derive(Serialize, Deserialize)]
pub struct Observation {
    #[serde(default)]
    pub source: Source,
    pub tag: String,
    pub runtime: Backend,
    pub name: CaseId,
    pub phase: String,
    pub cache: Cache,
    #[serde(flatten)]
    pub window: Window,
}

impl Observation {
    pub fn tuning_families(&self) -> Option<BTreeSet<String>> {
        let families: BTreeSet<_> = self
            .cache
            .keys()
            .filter(|k| k.starts_with("autotune/"))
            .filter_map(|k| k.rsplit('/').next())
            .map(str::to_owned)
            .collect();
        (!families.is_empty()).then_some(families)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn measurement(time_per_batch: f64) -> Window {
        Window {
            state: "state".into(),
            exit: -15,
            finite: true,
            loss_count: 179,
            tuning: 0,
            points: (1..=180)
                .map(|i| {
                    (
                        58. + (i as f64 - 10.).max(0.) * time_per_batch + i.min(10) as f64,
                        i * 64,
                    )
                })
                .collect(),
        }
    }

    #[test]
    fn median_excludes_warmup_and_averages_middle_rates() {
        let mut case = TrainingCase {
            source: Source::BurnExample,
            backend: Backend::Vulkan,
            example: CaseId::Guide,
            protocol: CaseId::Guide.protocol(),
            tuning_families: None,
            cold: measurement(1.),
            restart: measurement(1.),
            sustained: vec![
                measurement(0.125),
                measurement(0.5),
                measurement(1.),
                measurement(0.25),
            ],
        };
        assert_eq!(case.median_per_s(), 192.);
        case.restart.tuning = 1;
        case.sustained[2].tuning = 3;
        let summary = case.measurement().unwrap();
        assert_eq!(summary.samples_per_s, [512., 128., 64., 256.]);
        assert_eq!(summary.warm_tunes, 4);
    }

    #[test]
    fn replay_checks_batch_counts_and_monotonic_time() {
        let protocol = CaseId::Guide.protocol();
        let mut row = measurement(0.25);
        row.validate(180, protocol).unwrap();
        row.points[4].1 += 1;
        assert!(
            row.validate(180, protocol)
                .unwrap_err()
                .to_string()
                .contains("batch 5")
        );
        row.points[4].1 -= 1;
        row.points[4].0 = row.points[3].0;
        assert!(row.validate(180, protocol).is_err());
    }
}
