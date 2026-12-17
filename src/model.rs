//! Measurement protocol shared by the runner, archived results and the JSON export.
use anyhow::{Result, ensure};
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
pub enum Example {
    Guide,
    Mnist,
    AgNews,
}

impl Example {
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

#[derive(Serialize)]
pub struct TrainingCase {
    pub backend: Backend,
    pub example: Example,
    #[serde(flatten)]
    pub protocol: Protocol,
    pub tuning_families: Option<BTreeSet<String>>,
    pub cold: Window,
    pub restart: Window,
    pub sustained: Vec<Window>,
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
    /// A sustained window covers more than ten batches. Batch 10 ends warmup.
    fn rate_per_s(&self) -> f64 {
        let (start, first) = self.points[9];
        let (end, last) = self.points[self.points.len() - 1];
        (last - first) as f64 / (end - start)
    }
}

pub type Cache = BTreeMap<String, u32>;

/// Additional evidence retained in the local logs, outside the exported job.
#[derive(Serialize, Deserialize)]
pub struct Observation {
    pub tag: String,
    pub runtime: Backend,
    pub name: Example,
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
        let case = TrainingCase {
            backend: Backend::Vulkan,
            example: Example::Guide,
            protocol: Example::Guide.protocol(),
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
    }

    #[test]
    fn replay_checks_batch_counts_and_monotonic_time() {
        let protocol = Example::Guide.protocol();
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
