//! The benchmark package is embedded in the runner. Each side gets identical source
//! even when its Burn checkout has renamed or removed a training example.
use crate::model::{Backend, CaseId, Source};
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, io::Write, path::Path};

type File = (&'static str, &'static [u8]);

macro_rules! files {
    ($($path:literal),+ $(,)?) => {
        &[$(($path, include_bytes!(concat!("../workloads/", $path)) as &[u8])),+]
    };
}

const COMMON: &[File] = files!("Cargo.toml", "build.rs", "device.rs", "progress.rs");

fn definition(example: CaseId) -> (u32, &'static [File]) {
    match example {
        CaseId::Guide => (
            1,
            files!(
                "guide/data.rs",
                "guide/main.rs",
                "guide/model.rs",
                "guide/training.rs"
            ),
        ),
        CaseId::Mnist => (
            1,
            files!("mnist/data.rs", "mnist/main.rs", "mnist/model.rs"),
        ),
        CaseId::AgNews => (
            1,
            files!("ag-news/data.rs", "ag-news/main.rs", "ag-news/model.rs"),
        ),
    }
}

pub fn identity(example: CaseId) -> Source {
    let (version, sources) = definition(example);
    let mut digest = Sha256::new();
    for (name, bytes) in COMMON.iter().chain(sources) {
        for part in [name.as_bytes(), *bytes] {
            digest.update((part.len() as u64).to_le_bytes());
            digest.update(part);
        }
    }
    Source::Workload {
        version,
        source_hash: format!("{:x}", digest.finalize()),
    }
}

pub fn identities() -> BTreeMap<String, Source> {
    CaseId::ALL
        .iter()
        .map(|&e| (e.name().into(), identity(e)))
        .collect()
}

pub fn cargo_args(backend: Backend) -> Vec<String> {
    [
        "cargo",
        "build",
        "--release",
        "--locked",
        "-p",
        "pyrobolic-workloads",
        "--bins",
        "--features",
        &backend.to_string(),
        "--target-dir",
        "target",
    ]
    .map(str::to_owned)
    .into()
}

/// Register only the new local workspace member. Cargo still verifies the full
/// dependency graph under --locked, including the exact rand version for this tree.
pub fn install(tree: &Path, rand: &str) -> Result<()> {
    let dest = tree.join("examples/pyrobolic-workloads");
    fs::create_dir_all(tree.join("examples"))?;
    fs::create_dir(&dest)?;
    for &example in &CaseId::ALL {
        fs::create_dir(dest.join(example.name()))?;
    }
    for (name, bytes) in COMMON
        .iter()
        .chain(CaseId::ALL.into_iter().flat_map(|e| definition(e).1))
    {
        fs::write(dest.join(name), bytes)?;
    }
    ensure!(
        rand.starts_with("0.10.") && rand.bytes().all(|b| b.is_ascii_digit() || b == b'.'),
        "expected locked rand 0.10"
    );
    let mut lock = fs::OpenOptions::new()
        .append(true)
        .open(tree.join("Cargo.lock"))?;
    writeln!(
        lock,
        r#"
[[package]]
name = "pyrobolic-workloads"
version = "1.0.0"
dependencies = [
 "burn",
 "rand {rand}",
 "serde",
 "tokenizers",
]"#
    )?;
    Ok(())
}
