//! Reproducible training benchmarks and example QA for Burn.
mod build;
mod collect;
mod files;
mod host;
mod model;
mod process;
mod suite;
mod workflows;
mod workloads;

use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    pub command: Action,
}

#[derive(Subcommand)]
enum Action {
    /// Run a release QA workflow on a single Burn revision.
    #[command(subcommand)]
    Workflow(workflows::Workflow),
    /// Show host load, available storage and NVIDIA GPU activity.
    Status,
    /// Resolve revisions and inspect the selected suite without building.
    Plan(build::BuildArgs),
    /// Compile a pair of immutable Burn snapshots with their locked dependencies.
    Build {
        #[command(flatten)]
        args: build::BuildArgs,
        #[arg(long)]
        out: PathBuf,
    },
    /// Launch the staged suite on this host.
    Run(suite::Run),
    /// Reconstruct a job from saved window logs without running training.
    Replay(suite::Replay),
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Action::Workflow(workflows::Workflow::Examples(args)) => args.run()?,
        Action::Status => println!(
            "{}",
            serde_json::to_string_pretty(&host::Status::sample(Path::new("."))?)?
        ),
        Action::Plan(args) => println!(
            "{}",
            serde_json::to_string_pretty(&args.revisions.plan(args.suite)?)?
        ),
        Action::Build { args, out } => {
            println!(
                "{}",
                serde_json::to_string_pretty(&args.revisions.stage(&out, args.suite)?)?
            )
        }
        Action::Run(args) => args.run()?,
        Action::Replay(args) => args.replay()?,
    }
    Ok(())
}
