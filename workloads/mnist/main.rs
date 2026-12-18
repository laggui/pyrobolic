mod data;
#[path = "../device.rs"]
mod device;
mod model;
#[path = "../progress.rs"]
mod progress;

use burn::{
    data::{
        dataloader::DataLoaderBuilder,
        dataset::{transform::PartialDataset, vision::MnistDataset},
    },
    lr_scheduler::{
        composed::ComposedLrSchedulerConfig, cosine::CosineAnnealingLrSchedulerConfig,
        linear::LinearLrSchedulerConfig,
    },
    optim::AdamWConfig,
    train::{
        Learner, SupervisedTraining,
        metric::{AccuracyMetric, LossMetric},
    },
};
use std::sync::Arc;

fn main() {
    std::fs::create_dir_all("artifacts").expect("create training directory");
    let device = device::training_device();
    let model = model::Model::new(&device.autodiff());
    let digits = Arc::new(MnistDataset::train());
    let loader = |start, end, size| {
        DataLoaderBuilder::new(data::MnistBatcher::default())
            .batch_size(256)
            .shuffle(device::SEED)
            .num_workers(8)
            .build(data::AugmentedDigits {
                dataset: PartialDataset::new(digits.clone(), start, end),
                size,
            })
    };
    let train = loader(0, 55_000, 320_000);
    let valid = loader(55_000, 60_000, 5_000);
    let schedule = ComposedLrSchedulerConfig::new()
        .cosine(CosineAnnealingLrSchedulerConfig::new(1.0, 2000))
        .linear(LinearLrSchedulerConfig::new(1e-8, 1.0, 2000))
        .linear(LinearLrSchedulerConfig::new(1e-2, 1e-6, 10000));
    let optimizer = AdamWConfig::new()
        .with_cautious_weight_decay(true)
        .with_weight_decay(5e-5);
    SupervisedTraining::new("artifacts", train, valid)
        .renderer(Box::new(crate::progress::Reporter))
        .metrics((AccuracyMetric::new(), LossMetric::new()))
        .num_epochs(1)
        .launch(Learner::new(
            model,
            optimizer.init(),
            schedule.init().unwrap(),
        ));
}
