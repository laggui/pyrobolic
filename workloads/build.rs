// Burn changed the progress callback signatures during the 0.23 prereleases.
// Detect the actual API so two commits with the same package version still work.
fn main() {
    let path = "../../crates/burn-train/src/logger/progress.rs";
    println!("cargo:rerun-if-changed={path}");
    println!("cargo:rustc-check-cfg=cfg(progress_snapshot)");
    let logger = std::fs::read_to_string(path).expect("read Burn's progress logger API");
    if logger.contains("fn update_split(&mut self, progress: &Progress)") {
        println!("cargo:rustc-cfg=progress_snapshot");
    }
}
