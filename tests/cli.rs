//! Exercise the real CLI against isolated, short-lived stand-ins for Burn and nvidia-smi.
use rusqlite::Connection;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, os::unix::fs::PermissionsExt, path::Path, process::Command};

const GUIDE: &str = r#"#!/bin/sh
set -eu
mkdir -p target/guide/train/epoch-1 "$XDG_CACHE_HOME/cubecl"
db="$XDG_CACHE_HOME/cubecl/$CUBECL_ENVIRONMENT.db"
log=target/guide/experiment.log
: > "$log"
if [ ! -e "$db" ]; then
    cp "$XDG_CACHE_HOME/burn-dataset/fixture.db" "$db"
    echo 'Tuning matmul' > "$log"
fi
case "$PWD" in *-long) batches=180;; *) batches=60;; esac
i=0
while [ "$i" -lt "$batches" ]; do
    i=$((i+1))
    echo '0.5,1' >> target/guide/train/epoch-1/Loss.log
    case "$PWD" in
        *-candidate-*) echo "items: $((64*i))/60000" >&2;;
        *) echo "split: Progress { items_processed: $((64*i)), items_total: 60000 }";;
    esac
done
exec sleep 5
"#;

fn script(path: &Path, content: &str) {
    fs::write(path, content).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
}

fn fixture(root: &Path) -> Command {
    let hash = format!("{:x}", Sha256::digest(GUIDE.as_bytes()));
    let manifest = json!({
        "backend":"cuda","rustc":"rustc 1.100.0","command":[],"source_edits":{},
        "builds":{
            "baseline":{"burn":"before","cubecl":"1","cubek":"1"},
            "candidate":{"burn":"after","cubecl":"1","cubek":"1"}
        },
        "sha256":{"baseline/guide":hash,"candidate/guide":hash}
    });
    fs::write(root.join("manifest.json"), manifest.to_string()).unwrap();
    for side in ["baseline", "candidate"] {
        fs::create_dir(root.join(side)).unwrap();
        script(&root.join(side).join("guide"), GUIDE);
    }
    let db = Connection::open(root.join("fixture.db")).unwrap();
    db.execute_batch("CREATE TABLE entries(namespace TEXT);
        INSERT INTO entries VALUES ('throughput/0.12/probe-v6/cuda_ptx-sm89_NVIDIA-GeForce-RTX-4050-Laptop-GPU_mem1_par20'),
                                   ('autotune/0.12/cuda_ptx/forward');").unwrap();
    script(
        &root.join("nvidia-smi"),
        "#!/bin/sh\necho 'NVIDIA GeForce RTX 4050 Laptop GPU, 580, 0x28A110DE, fake-uuid, 0, 10, 35'\n",
    );
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_pyrobolic"));
    cmd.current_dir(root)
        .env("PATH", format!("{}:/usr/bin:/bin", root.display()))
        .args([
            "run",
            "--example",
            "guide",
            "--builds",
            ".",
            "--dataset",
            "test",
            "--data-dir",
            ".",
            "--runs",
            "2",
            "--out",
            "results",
        ]);
    cmd
}

#[test]
fn cache_reused_only_within_a_build_and_workload() {
    let dir = tempfile::tempdir().unwrap();
    let mut cmd = fixture(dir.path());
    let output = cmd.output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let path = dir.path().join("results/job.json");
    let contents = fs::read(&path).unwrap();
    let pair: Value = serde_json::from_slice(&contents).unwrap();
    assert_eq!(pair["schema_version"], 1);
    assert_eq!(pair["baseline"]["burn"], "before");
    assert_eq!(pair["candidate"]["burn"], "after");
    let workload = &pair["cases"][0];
    assert_eq!(workload["warmup_batches"], 10);
    assert_ne!(
        workload["baseline"]["cache_id"],
        workload["candidate"]["cache_id"]
    );
    assert!(!String::from_utf8_lossy(&contents).contains("points"));
    for side in ["baseline", "candidate"] {
        let raw: Value = serde_json::from_slice(
            &fs::read(dir.path().join(format!("results/{side}.json"))).unwrap(),
        )
        .unwrap();
        let case = &raw["cases"][0];
        let summary = &workload[side];
        assert_eq!(summary["cache_id"], case["cold"]["state"]);
        assert_eq!(summary["cold_s"], case["cold"]["points"][0][0]);
        assert_eq!(summary["restart_s"], case["restart"]["points"][0][0]);
        assert_eq!(summary["cold_tunes"], 1);
        assert_eq!(summary["warm_tunes"], 0);
        assert_eq!(summary["tuning_families"], json!(["forward"]));
        assert_eq!(summary["samples_per_s"].as_array().unwrap().len(), 2);
        assert_eq!(case["cold"]["tuning"], 1);
        assert_eq!(case["tuning_families"], json!(["forward"]));
        let sustained = case["sustained"].as_array().unwrap();
        assert_eq!(sustained.len(), 2);
        for run in sustained.iter().chain([&case["restart"]]) {
            assert_eq!(run["state"], case["cold"]["state"]);
            assert_eq!(run["tuning"], 0);
            assert_eq!(run["exit"], -15);
        }
    }
    assert!(!cmd.output().unwrap().status.success());
    assert_eq!(fs::read(path).unwrap(), contents);
}

#[test]
fn stale_binary_fails_before_creating_output() {
    let dir = tempfile::tempdir().unwrap();
    let mut cmd = fixture(dir.path());
    fs::write(dir.path().join("candidate/guide"), "stale").unwrap();
    let output = cmd.output().unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("binary changed"));
    assert!(!dir.path().join("results").exists());
}
