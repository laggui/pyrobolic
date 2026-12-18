//! Resolve immutable revisions before compiling either side of a comparison.
use crate::{
    files,
    model::{Backend, Build, CaseId, Pair, Source},
    workflows::examples,
    workloads,
};
use anyhow::{Context, Result, ensure};
use clap::{Args, ValueEnum};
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
pub struct BuildArgs {
    #[command(flatten)]
    pub revisions: Revisions,
    /// Benchmark fixed sources or exercise each revision's own examples.
    #[arg(long, value_enum, default_value_t = SuiteKind::Workloads)]
    pub suite: SuiteKind,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SuiteKind {
    Workloads,
    // Manifests predating the split always staged the original examples.
    #[default]
    Examples,
}

impl SuiteKind {
    pub fn cases(self) -> Vec<CaseId> {
        match self {
            Self::Workloads => CaseId::ALL.to_vec(),
            Self::Examples => examples::ids().into(),
        }
    }
}

#[derive(Args)]
pub struct Target {
    /// Local Git clone containing the requested Burn revision(s).
    #[arg(long, default_value_os_t = std::env::home_dir().unwrap_or_default().join("workspace/burn"))]
    pub repo: PathBuf,
    #[arg(long, value_enum, default_value_t = Backend::Vulkan)]
    pub backend: Backend,
}

#[derive(Args)]
pub struct Revisions {
    #[command(flatten)]
    pub target: Target,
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

pub type Edits = BTreeMap<String, (String, String)>;

#[derive(Serialize, Deserialize)]
pub struct Plan {
    #[serde(default)]
    pub suite: SuiteKind,
    #[serde(default)]
    pub workloads: BTreeMap<String, Source>,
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

impl Plan {
    fn verify_sources(&self) -> Result<()> {
        let expected = match self.suite {
            SuiteKind::Examples => BTreeMap::new(),
            SuiteKind::Workloads => workloads::identities(),
        };
        ensure!(
            self.workloads == expected,
            "workload sources changed since build, rebuild the suite"
        );
        Ok(())
    }

    pub fn source(&self, example: CaseId) -> Source {
        self.workloads
            .get(example.name())
            .cloned()
            .unwrap_or_default()
    }
}

impl Manifest {
    pub fn verify(&self, root: &Path, examples: &[CaseId]) -> Result<()> {
        self.plan.verify_sources()?;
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

impl Revisions {
    pub fn resolve(&self) -> Result<Pair<Build>> {
        Ok(Pair {
            baseline: self.target.resolve_ref(&self.baseline)?,
            candidate: self.target.resolve_ref(&self.candidate)?,
        })
    }

    pub fn plan(&self, suite: SuiteKind) -> Result<Plan> {
        let builds = self.resolve()?;
        let (source_edits, command, workloads) = match suite {
            SuiteKind::Examples => (
                examples::edits(self.target.backend, &examples::ids()),
                examples::cargo_args(self.target.backend, &examples::ids()),
                BTreeMap::new(),
            ),
            SuiteKind::Workloads => (
                Edits::new(),
                workloads::cargo_args(self.target.backend),
                workloads::identities(),
            ),
        };
        for build in [&builds.baseline, &builds.candidate] {
            for (file, (old, _)) in &source_edits {
                let source = files::output(
                    self.target
                        .git()
                        .args(["show", &format!("{}:{file}", build.burn)]),
                )?;
                ensure!(
                    source.matches(old).count() == 1,
                    "unexpected example layout in {}:{file}",
                    build.burn
                );
            }
        }
        Ok(Plan {
            builds,
            backend: self.target.backend,
            source_edits,
            command,
            suite,
            workloads,
        })
    }

    pub fn stage(&self, out: &Path, suite: SuiteKind) -> Result<Manifest> {
        let plan = self.plan(suite)?;
        files::new_dir(out)?;
        let mut sha256 = BTreeMap::new();
        let mut rustc = None;
        for (side, revision) in [
            ("baseline", &plan.builds.baseline),
            ("candidate", &plan.builds.candidate),
        ] {
            let tmp = tempfile::tempdir_in(out)?;
            let tree = tmp.path();
            let version =
                self.target
                    .compile(revision, tree, suite, &plan.source_edits, &plan.command)?;
            ensure!(
                rustc.get_or_insert_with(|| version.clone()) == &version,
                "Rust toolchains differ"
            );
            fs::create_dir(out.join(side))?;
            for example in suite.cases() {
                let binary = match suite {
                    SuiteKind::Workloads => example.name(),
                    SuiteKind::Examples => examples::binary(example)?,
                };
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

impl Target {
    fn git(&self) -> Command {
        let mut command = Command::new("git");
        command.arg("-C").arg(&self.repo);
        command
    }

    pub fn resolve_ref(&self, reference: &str) -> Result<Build> {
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

    pub fn compile(
        &self,
        build: &Build,
        tree: &Path,
        suite: SuiteKind,
        edits: &Edits,
        command: &[String],
    ) -> Result<String> {
        self.export(&build.burn, tree, suite, edits)?;
        let version = files::output(Command::new("rustc").arg("-V").current_dir(tree))?;
        let status = Command::new("cargo")
            .args(&command[1..])
            .current_dir(tree)
            .status()?;
        ensure!(
            status.success(),
            "building {} failed with {status}",
            build.burn
        );
        Ok(version)
    }

    fn export(&self, commit: &str, tree: &Path, suite: SuiteKind, edits: &Edits) -> Result<()> {
        let mut archive = tempfile::tempfile_in(tree)?;
        let status = self
            .git()
            .args(["archive", commit])
            .stdout(archive.try_clone()?)
            .status()?;
        ensure!(status.success(), "git archive failed for {commit}");
        archive.rewind()?;
        tar::Archive::new(archive).unpack(tree)?;
        if suite == SuiteKind::Workloads {
            let lock: Lockfile = toml::from_str(&fs::read_to_string(tree.join("Cargo.lock"))?)?;
            let mut versions = lock
                .package
                .iter()
                .filter(|pkg| pkg.name == "rand" && pkg.version.starts_with("0.10."));
            let rand = versions
                .next()
                .context("workloads require locked rand 0.10")?;
            ensure!(versions.next().is_none(), "ambiguous locked rand 0.10");
            workloads::install(tree, &rand.version)?;
        }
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
