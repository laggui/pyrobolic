use anyhow::{Context, Result, ensure};
use serde::{Serialize, de::DeserializeOwned};
use std::{
    fs::{self, File},
    io::Write,
    path::Path,
    process::Command,
};

pub fn new_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(path).with_context(|| format!("creating new directory {}", path.display()))
}

pub fn read<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let bytes = fs::read(path).with_context(|| path.display().to_string())?;
    serde_json::from_slice(&bytes).with_context(|| path.display().to_string())
}

pub fn write(path: &Path, data: &impl Serialize) -> Result<()> {
    let mut bytes = serde_json::to_vec(data)?;
    bytes.push(b'\n');
    File::create_new(path)?.write_all(&bytes)?;
    Ok(())
}

pub fn output(cmd: &mut Command) -> Result<String> {
    let result = cmd.output().with_context(|| format!("starting {cmd:?}"))?;
    ensure!(
        result.status.success(),
        "{cmd:?} failed: {}{}",
        String::from_utf8_lossy(&result.stderr),
        String::from_utf8_lossy(&result.stdout)
    );
    Ok(String::from_utf8(result.stdout)?.trim().to_owned())
}
