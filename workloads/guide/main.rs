mod data;
#[path = "../device.rs"]
mod device;
mod model;
#[path = "../progress.rs"]
mod progress;
mod training;

fn main() {
    let config = training::TrainingConfig::new(
        model::ModelConfig::new(10, 512),
        burn::optim::AdamConfig::new(),
    )
    .with_seed(device::SEED);
    training::train("target/guide", config, device::training_device());
}
