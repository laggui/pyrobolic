//! Host observations and evidence of the actual device selected by CubeCL.
use crate::{
    files,
    model::{Backend, Cache, Environment},
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{collections::BTreeSet, fs, path::Path, process::Command};

#[derive(Serialize)]
pub struct Status {
    pub logical_cpus: usize,
    pub load_1m: f64,
    pub free_gib: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_pressure_10s_pct: Option<f64>,
    pub gpu: Gpu,
}

#[derive(Serialize)]
pub struct Gpu {
    pub name: String,
    pub driver_version: String,
    #[serde(rename = "pci.device_id")]
    pub pci_id: String,
    pub uuid: String,
    #[serde(rename = "utilization.gpu")]
    pub utilization_pct: String,
    #[serde(rename = "memory.used")]
    pub used_mib: String,
    #[serde(rename = "temperature.gpu")]
    pub temperature_c: String,
}

impl Status {
    pub fn start(out: &Path) -> Result<Self> {
        let before = Self::sample(out)?;
        files::write(&out.join("host-before.json"), &before)?;
        if before.load_1m >= before.logical_cpus as f64 {
            eprintln!("Warning: high host load may distort timing. See host-before.json.");
        }
        Ok(before)
    }

    pub fn environment(&self, rustc: &str, dataset: &str) -> Result<Environment> {
        let version = rustc
            .split_whitespace()
            .nth(1)
            .context("invalid rustc version")?;
        Ok(Environment {
            hardware_id: hardware_id(&self.gpu.name),
            driver: self.gpu.driver_version.clone(),
            toolchain: format!("rust-{version}"),
            precision: "f32-default",
            dataset: dataset.to_owned(),
        })
    }

    pub fn finish(&self, out: &Path) -> Result<()> {
        let after = Self::sample(out)?;
        files::write(&out.join("host-after.json"), &after)?;
        ensure!(
            self.gpu.uuid == after.gpu.uuid && self.gpu.driver_version == after.gpu.driver_version,
            "GPU or driver changed during collection"
        );
        Ok(())
    }

    pub fn sample(dir: &Path) -> Result<Self> {
        let stats = rustix::fs::statvfs(dir)?;
        let free = stats.f_bavail as f64 * stats.f_frsize as f64 / (1u64 << 30) as f64;
        let load = fs::read_to_string("/proc/loadavg")?;
        let pressure = fs::read_to_string("/proc/pressure/cpu").ok();
        Ok(Self {
            logical_cpus: std::thread::available_parallelism()?.get(),
            load_1m: load
                .split_whitespace()
                .next()
                .context("missing CPU load")?
                .parse()?,
            free_gib: (free * 10.).round() / 10.,
            cpu_pressure_10s_pct: pressure
                .as_deref()
                .and_then(|s| s.split_whitespace().find_map(|s| s.strip_prefix("avg10=")))
                .map(str::parse)
                .transpose()?,
            gpu: Gpu::detect()?,
        })
    }
}

impl Gpu {
    fn detect() -> Result<Self> {
        let output = files::output(Command::new("nvidia-smi").args([
            "--query-gpu=name,driver_version,pci.device_id,uuid,utilization.gpu,memory.used,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]))?;
        ensure!(output.lines().count() == 1, "expected one NVIDIA GPU");
        let [
            name,
            driver_version,
            pci_id,
            uuid,
            utilization_pct,
            used_mib,
            temperature_c,
        ]: [String; 7] = output
            .split(',')
            .map(|s| s.trim().to_owned())
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|_| anyhow::anyhow!("unexpected nvidia-smi output"))?;
        Ok(Self {
            name,
            driver_version,
            pci_id,
            uuid,
            utilization_pct,
            used_mib,
            temperature_c,
        })
    }
}

pub fn hardware_id(name: &str) -> String {
    let lower = name.to_ascii_lowercase().replace("geforce ", "");
    let model = lower.strip_suffix(" gpu").unwrap_or(&lower);
    let parts: Vec<_> = model
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect();
    format!("1x-{}", parts.join("-"))
}

pub fn check_device(
    cache: &Cache,
    backend: Backend,
    expected: &str,
    pci_id: Option<&str>,
) -> Result<()> {
    // The throughput probe includes the adapter name even when the tune key only records an ordinal.
    let probes: BTreeSet<_> = cache
        .keys()
        .filter(|k| k.starts_with("throughput/"))
        .filter_map(|k| k.rsplit('/').next())
        .collect();
    ensure!(
        probes.len() == 1,
        "expected one CubeCL device probe, found {probes:?}"
    );
    let probe = probes.first().context("missing probe")?;
    let prefix = match backend {
        Backend::Vulkan => "wgpu-spirv-",
        Backend::Cuda => "cuda_",
    };
    let model = probe
        .split("_mem")
        .next()
        .and_then(|s| s.rsplit('_').next())
        .context("missing device name")?;
    ensure!(
        probe.starts_with(prefix) && hardware_id(&model.replace('-', " ")) == expected,
        "expected {backend} on {expected}, observed {probe}"
    );
    if let (Backend::Vulkan, Some(id)) = (backend, pci_id) {
        let pci = u32::from_str_radix(id.trim_start_matches("0x"), 16)?;
        ensure!(
            probe.contains(&format!("_spirv-{}-{}_", pci & 65535, pci >> 16)),
            "PCI mismatch for {id} in {probe}"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const PROBE: &str = "throughput/0.12/probe-v6/wgpu-spirv-_spirv-4318-10401_NVIDIA-GeForce-RTX-4050-Laptop-GPU_mem1_par20";
    const DEVICE: &str = "1x-nvidia-rtx-4050-laptop";

    #[test]
    fn verifies_device_backend_and_pci() {
        let cache = Cache::from([(PROBE.into(), 1)]);
        assert_eq!(hardware_id("NVIDIA GeForce RTX 4050 Laptop GPU"), DEVICE);
        check_device(&cache, Backend::Vulkan, DEVICE, Some("0x28A110DE")).unwrap();
        assert!(check_device(&cache, Backend::Cuda, DEVICE, None).is_err());
        assert!(check_device(&cache, Backend::Vulkan, "1x-other", None).is_err());
        assert!(check_device(&cache, Backend::Vulkan, DEVICE, Some("0x268410DE")).is_err());
    }

    #[test]
    fn missing_or_ambiguous_device_evidence_is_rejected() {
        let cache = Cache::from([(PROBE.into(), 1), (format!("{PROBE}-other"), 1)]);
        for probes in [Cache::new(), cache] {
            assert!(check_device(&probes, Backend::Vulkan, DEVICE, None).is_err());
        }
    }
}
