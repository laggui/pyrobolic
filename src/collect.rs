//! Each workload/build pair owns one cache shared by all its process launches.
use crate::{
    files,
    model::{Backend, Cache, CaseId, Observation, Source},
    process::Launch,
};
use anyhow::{Context, Result};
use rusqlite::{Connection, OpenFlags};
use std::{
    os::unix::fs::symlink,
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};
use tempfile::TempDir;
use uuid::Uuid;

pub struct Collector {
    binary: PathBuf,
    cache: TempDir,
    state: String,
    source: Source,
}

impl Collector {
    pub fn new(binary: PathBuf, dataset: &Path, source: Source) -> Result<Self> {
        let cache = tempfile::Builder::new().prefix("pyrobolic-").tempdir()?;
        for dir in ["gl", "cuda"] {
            std::fs::create_dir(cache.path().join(dir))?;
        }
        symlink(dataset.canonicalize()?, cache.path().join("burn-dataset"))?;
        Ok(Self {
            binary,
            source,
            cache,
            state: Uuid::new_v4().simple().to_string(),
        })
    }

    pub fn collect(
        &self,
        dir: &Path,
        backend: Backend,
        name: CaseId,
        phase: &str,
        batches: usize,
    ) -> Result<Observation> {
        files::new_dir(dir)?;
        let artifacts = match name {
            CaseId::Guide => "target/guide",
            _ => "artifacts",
        };
        let launch = Launch {
            dir,
            artifacts: Path::new(artifacts),
            state: &self.state,
            batches,
            controlled: matches!(self.source, Source::Workload { .. }),
            batch_size: name.protocol().batch_size,
            timeout: Duration::from_secs(300),
        };
        eprintln!("Measuring {}", dir.display());
        let window = launch.train(self.command(backend)?)?;
        let row = Observation {
            source: self.source.clone(),
            tag: dir
                .file_name()
                .context("missing window name")?
                .to_string_lossy()
                .into_owned(),
            runtime: backend,
            name,
            phase: phase.into(),
            window,
            cache: self.entries(dir)?,
        };
        files::write(&dir.join("result.json"), &row)?;
        Ok(row)
    }
}

impl Collector {
    fn command(&self, backend: Backend) -> Result<Command> {
        let mut cmd = Command::new(&self.binary);
        let cache = self.cache.path();
        cmd.env("BURN_DEVICE", backend.to_string())
            .env("CUBECL_ENVIRONMENT", &self.state)
            .env("XDG_CACHE_HOME", cache)
            .env("CUDA_CACHE_PATH", cache.join("cuda"))
            .env("__GL_SHADER_DISK_CACHE_PATH", cache.join("gl"))
            .env("CUBECL_WGPU_DEFAULT_DEVICE", "DiscreteGpu(0)");
        if backend == Backend::Vulkan {
            let icd = Path::new("/usr/share/vulkan/icd.d/nvidia_icd.json");
            cmd.env(
                "VK_DRIVER_FILES",
                icd.canonicalize().context("missing NVIDIA Vulkan ICD")?,
            );
        }
        for key in [
            "CUBECL_AUTOTUNE_RACE",
            "CUBECL_THROUGHPUT_PROBE",
            "CUBECL_AUTOTUNE_LEVEL",
        ] {
            cmd.env_remove(key);
        }
        Ok(cmd)
    }

    fn entries(&self, dir: &Path) -> Result<Cache> {
        let name = format!("{}.db", self.state);
        // CubeCL defaults to the outermost Cargo workspace and otherwise uses XDG.
        let workspace = dir
            .ancestors()
            .filter(|p| p.join("Cargo.toml").is_file())
            .last();
        let path = workspace
            .map(|p| p.join("target/environment").join(&name))
            .filter(|path| path.is_file())
            .unwrap_or_else(|| self.cache.path().join("cubecl").join(name));
        let conn = Connection::open_with_flags(&path, OpenFlags::SQLITE_OPEN_READ_ONLY)
            .with_context(|| format!("reading CubeCL cache {}", path.display()))?;
        let mut query = conn.prepare(
            "SELECT namespace, count(*) FROM entries
            WHERE namespace LIKE 'autotune/%' OR namespace LIKE 'throughput/%' GROUP BY namespace",
        )?;
        let rows = query.query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }
}
