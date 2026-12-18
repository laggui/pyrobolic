//! Wall-clock measurements of bounded training processes.
use anyhow::{Context, Result, ensure};
use rustix::{
    event::{PollFd, PollFlags, Timespec, poll},
    process::{Pid, Signal, kill_process},
};
use std::{
    fs::{self, File},
    io::{self, BufRead, BufReader, BufWriter, Read, Write},
    os::unix::process::ExitStatusExt,
    path::Path,
    process::{Child, Command},
    time::{Duration, Instant},
};

use crate::model::Window;

pub struct Launch<'a> {
    pub dir: &'a Path,
    pub artifacts: &'a Path,
    pub state: &'a str,
    pub controlled: bool,
    pub batches: usize,
    pub batch_size: usize,
    pub timeout: Duration,
}

impl Launch<'_> {
    pub fn train(&self, mut command: Command) -> Result<Window> {
        let mut log = BufWriter::new(File::create_new(self.dir.join("console.log"))?);
        let (mut reader, writer) = io::pipe()?;
        command
            .current_dir(self.dir)
            .stdout(writer.try_clone()?)
            .stderr(writer);
        let start = Instant::now();
        let mut child = command.spawn()?;
        drop(command); // Only the child should keep the write end open.
        let result = self.monitor(&mut child, &mut reader, &mut log, start);
        if result.is_err() {
            let _ = child.kill();
            let _ = child.wait();
        }
        let (points, exit) = result?;
        log.flush()?;
        ensure!(matches!(exit, 0 | -15), "training exited with {exit}");
        let root = self.dir.join(self.artifacts);
        let loss_count = count_losses(&root.join("train/epoch-1/Loss.log"))?;
        let tuning = extract_tuning(&root.join("experiment.log"), &self.dir.join("tuning.log"))?;
        Ok(Window {
            state: self.state.to_owned(),
            exit,
            finite: true,
            loss_count,
            tuning,
            points,
        })
    }
}

impl Launch<'_> {
    fn monitor(
        &self,
        child: &mut Child,
        reader: &mut io::PipeReader,
        log: &mut impl Write,
        start: Instant,
    ) -> Result<(Vec<(f64, usize)>, i32)> {
        let mut points = Vec::with_capacity(self.batches);
        let mut line = Vec::new();
        let mut buf = [0; 8192];
        // Poll before every read so a silent process or a partial line cannot defeat the deadline.
        while points.len() < self.batches {
            let left = self
                .timeout
                .checked_sub(start.elapsed())
                .context("training timed out")?;
            let timeout = Timespec::try_from(left)?;
            let mut fds = [PollFd::new(&*reader, PollFlags::IN)];
            ensure!(poll(&mut fds, Some(&timeout))? != 0, "training timed out");
            let len = reader.read(&mut buf)?;
            ensure!(
                len > 0,
                "training stopped at {} of {} batches, see console.log",
                points.len(),
                self.batches
            );
            for chunk in buf[..len].split_inclusive(|&b| b == b'\n') {
                line.extend_from_slice(chunk);
                if !line.ends_with(b"\n") {
                    continue;
                }
                let time = start.elapsed().as_secs_f64();
                write!(log, "{time:.6} ")?;
                log.write_all(&line)?;
                if let Some(count) = progress(&line, self.controlled)
                    && count != points.len() * self.batch_size
                {
                    ensure!(
                        count == (points.len() + 1) * self.batch_size,
                        "unexpected progress at {count} items"
                    );
                    points.push((time, count));
                }
                line.clear();
                if points.len() == self.batches {
                    break;
                }
            }
        }
        kill_process(Pid::from_child(child), Signal::TERM)?;
        loop {
            if let Some(status) = child.try_wait()? {
                let code = status
                    .code()
                    .or_else(|| status.signal().map(|sig| -sig))
                    .context("missing exit code")?;
                return Ok((points, code));
            }
            ensure!(
                start.elapsed() < self.timeout,
                "training timed out during shutdown"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

fn progress(line: &[u8], controlled: bool) -> Option<usize> {
    let text = std::str::from_utf8(line).ok()?;
    if controlled {
        return text
            .strip_prefix("pyrobolic-items ")?
            .trim_end()
            .parse()
            .ok();
    }
    let rest = text.strip_prefix("items: ").or_else(|| {
        text.split_once("split: Progress { items_processed: ")
            .map(|(_, rest)| rest)
    })?;
    rest.split(|c: char| !c.is_ascii_digit())
        .next()?
        .parse()
        .ok()
}

fn count_losses(path: &Path) -> Result<usize> {
    let mut count = 0;
    for line in BufReader::new(File::open(path)?).lines() {
        let line = line?;
        if line.trim().is_empty() || line.ends_with(",final") {
            continue;
        }
        let loss = line
            .split(',')
            .next()
            .context("empty loss")?
            .parse::<f64>()?;
        ensure!(loss.is_finite(), "non-finite loss at batch {}", count + 1);
        count += 1;
    }
    Ok(count)
}

// Legacy CUDA experiment logs can exceed 1 GiB per launch.
fn extract_tuning(source: &Path, target: &Path) -> Result<usize> {
    let mut input = BufReader::new(File::open(source)?);
    let mut out = BufWriter::new(File::create_new(target)?);
    let mut line = Vec::new();
    let mut tunes = 0;
    while input.read_until(b'\n', &mut line)? != 0 {
        let count = String::from_utf8_lossy(&line).matches("Tuning ").count();
        if count > 0 {
            tunes += count;
            out.write_all(&line)?;
        }
        line.clear();
    }
    out.flush()?;
    fs::remove_file(source)?;
    Ok(tunes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_line_cannot_block_shutdown() {
        let dir = tempfile::tempdir().unwrap();
        let launch = Launch {
            dir: dir.path(),
            artifacts: Path::new("target/guide"),
            state: "isolated",
            controlled: false,
            batches: 60,
            batch_size: 64,
            timeout: Duration::from_millis(100),
        };
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "printf 'items: '; exec sleep 5"]);
        let error = launch.train(cmd).err().unwrap();
        assert!(error.to_string().contains("timed out"), "{error}");
    }

    #[test]
    fn invalid_loss_is_rejected_before_export() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("Loss.log");
        fs::write(&path, "0.25,1\nNaN,1\n").unwrap();
        assert!(count_losses(&path).is_err());
    }
}
