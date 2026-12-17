//! Paired release QA for Burn training examples.
mod build;
mod collect;
mod files;
mod host;
mod model;
mod process;
mod suite;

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
    /// Show host load, available storage and NVIDIA GPU activity.
    Status,
    /// Resolve revisions and check example layouts without building.
    Plan(build::Revisions),
    /// Compile a pair of immutable Burn snapshots with their locked dependencies.
    Build {
        #[command(flatten)]
        revisions: build::Revisions,
        #[arg(long)]
        out: PathBuf,
    },
    /// Launch the staged examples on this host.
    Run(suite::Run),
    /// Reconstruct a job from saved window logs without launching any examples.
    Replay(suite::Replay),
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Action::Status => println!(
            "{}",
            serde_json::to_string_pretty(&host::Status::sample(Path::new("."))?)?
        ),
        Action::Plan(args) => println!("{}", serde_json::to_string_pretty(&args.plan()?)?),
        Action::Build { revisions, out } => {
            println!("{}", serde_json::to_string_pretty(&revisions.stage(&out)?)?)
        }
        Action::Run(args) => args.run()?,
        Action::Replay(args) => args.replay()?,
    }
    Ok(())
}
