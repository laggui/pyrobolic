//! Resolve immutable revisions before compiling either side of a comparison.
use crate::{
    files,
    model::{Backend, Build, Example, Pair},
};
use anyhow::{Context, Result, ensure};
use clap::Args;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, Seek},
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Args)]
pub struct Revisions {
    /// Local Git clone containing both Burn revisions.
    #[arg(long, default_value_os_t = std::env::home_dir().unwrap_or_default().join("workspace/burn"))]
    pub repo: PathBuf,
    #[arg(long, value_enum, default_value_t = Backend::Vulkan)]
    pub backend: Backend,
    #[arg(long)]
    pub baseline: String,
    #[arg(long)]
    pub candidate: String,
}

#[derive(Deserialize)]
struct Lockfile {
    pub package: Vec<Package>,
}

#[derive(Deserialize)]
struct Package {
    pub name: String,
    pub version: String,
    pub source: Option<String>,
}

impl Lockfile {
    fn revision(&self, name: &str) -> Result<String> {
        let mut matches = self.package.iter().filter(|p| p.name == name);
        let dep = matches
            .next()
            .with_context(|| format!("missing {name} in Cargo.lock"))?;
        ensure!(
            matches.next().is_none(),
            "ambiguous {name} versions in Cargo.lock"
        );
        let source = dep
            .source
            .as_deref()
            .with_context(|| format!("unlocked {name} dependency"))?;
        if source.starts_with("git+") {
            return Ok(source
                .rsplit_once('#')
                .context("missing git commit in Cargo.lock")?
                .1
                .to_owned());
        }
        Ok(dep.version.clone())
    }
}

type Edits = BTreeMap<String, (String, String)>;

#[derive(Serialize, Deserialize)]
pub struct Plan {
    pub backend: Backend,
    pub builds: Pair<Build>,
    pub command: Vec<String>,
    pub source_edits: Edits,
}

#[derive(Serialize, Deserialize)]
pub struct Manifest {
    #[serde(flatten)]
    pub plan: Plan,
    pub rustc: String,
    pub sha256: BTreeMap<String, String>,
}

impl Manifest {
    pub fn verify(&self, root: &Path, examples: &[Example]) -> Result<()> {
        for side in ["baseline", "candidate"] {
            for example in examples {
                let key = format!("{side}/{}", example.name());
                let expected = self
                    .sha256
                    .get(&key)
                    .with_context(|| format!("missing digest for {key}"))?;
                ensure!(
                    &digest(&root.join(&key))? == expected,
                    "binary changed since build: {key}"
                );
            }
        }
        Ok(())
    }
}

fn digest(path: &Path) -> Result<String> {
    let mut hasher = Sha256::new();
    io::copy(
        &mut File::open(path).with_context(|| path.display().to_string())?,
        &mut hasher,
    )?;
    Ok(format!("{:x}", hasher.finalize()))
}

fn edits(backend: Backend) -> Edits {
    let mut changes = Edits::new();
    for (file, old) in [
        (
            "examples/mnist/src/training.rs",
            r#""/tmp/burn-example-mnist""#,
        ),
        (
            "examples/text-classification/examples/ag-news-train.rs",
            r#""/tmp/text-classification-ag-news""#,
        ),
    ] {
        changes.insert(file.into(), (old.into(), r#""artifacts""#.into()));
    }
    if backend == Backend::Cuda {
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

fn cargo_args(backend: Backend) -> Vec<String> {
    // Keep the joint feature selection identical on both revisions.
    let features = format!("burn/cuda,guide/vulkan,mnist/{backend},text-classification/{backend}");
    [
        "cargo",
        "build",
        "--release",
        "--locked",
        "-p",
        "burn",
        "-p",
        "guide",
        "-p",
        "mnist",
        "-p",
        "text-classification",
        "--bin",
        "train",
        "--example",
        "mnist",
        "--example",
        "ag-news-train",
        "--features",
        &features,
        "--target-dir",
        "target",
    ]
    .map(str::to_owned)
    .into()
}

impl Revisions {
    pub fn resolve(&self) -> Result<Pair<Build>> {
        Ok(Pair {
            baseline: self.resolve_ref(&self.baseline)?,
            candidate: self.resolve_ref(&self.candidate)?,
        })
    }

    pub fn plan(&self) -> Result<Plan> {
        let builds = self.resolve()?;
        let source_edits = edits(self.backend);
        for build in [&builds.baseline, &builds.candidate] {
            for (file, (old, _)) in &source_edits {
                let source =
                    files::output(self.git().args(["show", &format!("{}:{file}", build.burn)]))?;
                ensure!(
                    source.matches(old).count() == 1,
                    "unexpected example layout in {}:{file}",
                    build.burn
                );
            }
        }
        Ok(Plan {
            builds,
            backend: self.backend,
            source_edits,
            command: cargo_args(self.backend),
        })
    }

    pub fn stage(&self, out: &Path) -> Result<Manifest> {
        let plan = self.plan()?;
        files::new_dir(out)?;
        let mut sha256 = BTreeMap::new();
        let mut rustc = None;
        for (side, revision) in [
            ("baseline", &plan.builds.baseline),
            ("candidate", &plan.builds.candidate),
        ] {
            let tmp = tempfile::tempdir_in(out)?;
            let tree = tmp.path();
            self.export(&revision.burn, tree, &plan.source_edits)?;
            let version = files::output(Command::new("rustc").arg("-V").current_dir(tree))?;
            ensure!(
                rustc.get_or_insert_with(|| version.clone()) == &version,
                "Rust toolchains differ"
            );
            let status = Command::new("cargo")
                .args(&plan.command[1..])
                .current_dir(tree)
                .status()?;
            ensure!(status.success(), "building {side} failed with {status}");
            fs::create_dir(out.join(side))?;
            for (example, binary) in [
                (Example::Guide, "train"),
                (Example::Mnist, "examples/mnist"),
                (Example::AgNews, "examples/ag-news-train"),
            ] {
                let key = format!("{side}/{}", example.name());
                let path = out.join(&key);
                fs::rename(tree.join("target/release").join(binary), &path)?;
                sha256.insert(key, digest(&path)?);
            }
        }
        let manifest = Manifest {
            plan,
            rustc: rustc.context("no toolchain")?,
            sha256,
        };
        files::write(&out.join("manifest.json"), &manifest)?;
        Ok(manifest)
    }
}

impl Revisions {
    fn git(&self) -> Command {
        let mut command = Command::new("git");
        command.arg("-C").arg(&self.repo);
        command
    }

    fn resolve_ref(&self, reference: &str) -> Result<Build> {
        let burn = files::output(self.git().args([
            "rev-parse",
            "--verify",
            "--end-of-options",
            &format!("{reference}^{{commit}}"),
        ]))?;
        let lock: Lockfile = toml::from_str(&files::output(
            self.git().args(["show", &format!("{burn}:Cargo.lock")]),
        )?)?;
        Ok(Build {
            burn,
            cubecl: lock.revision("cubecl")?,
            cubek: lock.revision("cubek")?,
        })
    }

    fn export(&self, commit: &str, tree: &Path, edits: &Edits) -> Result<()> {
        let mut archive = tempfile::tempfile_in(tree)?;
        let status = self
            .git()
            .args(["archive", commit])
            .stdout(archive.try_clone()?)
            .status()?;
        ensure!(status.success(), "git archive failed for {commit}");
        archive.rewind()?;
        tar::Archive::new(archive).unpack(tree)?;
        for (name, (old, new)) in edits {
            let path = tree.join(name);
            let source = fs::read_to_string(&path)?;
            ensure!(source.matches(old).count() == 1, "cannot adapt {name}");
            fs::write(path, source.replace(old, new))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn git_resolution_uses_the_locked_commit_not_the_requested_branch() {
        let lock:Lockfile=toml::from_str(r#"
            [[package]]
            name = "cubecl"
            version = "0.11.1"
            source = "registry+https://github.com/rust-lang/crates.io-index"
            [[package]]
            name = "cubek"
            version = "0.4.0-pre.3"
            source = "git+https://github.com/tracel-ai/cubek?branch=main#035cee148a3fb9ff58906a02f8bad1a2f42011f0"
        "#).unwrap();
        assert_eq!(lock.revision("cubecl").unwrap(), "0.11.1");
        assert_eq!(
            lock.revision("cubek").unwrap(),
            "035cee148a3fb9ff58906a02f8bad1a2f42011f0"
        );
    }
}
