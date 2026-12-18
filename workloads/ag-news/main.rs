mod data;
#[path = "../device.rs"]
mod device;
mod model;
#[path = "../progress.rs"]
mod progress;

use burn::{
    data::{
        dataloader::DataLoaderBuilder,
        dataset::transform::{SamplerDataset, SamplerDatasetOptions},
    },
    lr_scheduler::noam::NoamLrSchedulerConfig,
    nn::{attention::SeqLengthOption, transformer::TransformerEncoderConfig},
    optim::{AdamConfig, decay::WeightDecayConfig},
    train::{
        Learner, SupervisedTraining,
        metric::{AccuracyMetric, LossMetric},
    },
};
use data::{AgNewsDataset, TextClassificationBatcher};
use std::sync::Arc;

fn main() {
    std::fs::create_dir_all("artifacts").expect("create training directory");
    let device = device::training_device();
    let tokenizer =
        Arc::new(tokenizers::Tokenizer::from_pretrained("bert-base-cased", None).unwrap());
    let length = SeqLengthOption::Fixed(256);
    let encoder = TransformerEncoderConfig::new(128, 512, 4, 4)
        .with_norm_first(true)
        .with_quiet_softmax(true);
    let model = model::TextClassificationModelConfig::new(
        encoder,
        4,
        tokenizer.get_vocab_size(true),
        length,
    )
    .init(&device.autodiff());
    let batcher = TextClassificationBatcher {
        tokenizer,
        seq_length: length,
    };
    let loader = |dataset: AgNewsDataset, size| {
        let options = SamplerDatasetOptions::default()
            .with_fixed_size(size)
            .with_seed(device::SEED);
        DataLoaderBuilder::new(batcher.clone())
            .batch_size(32)
            .num_workers(1)
            .build(SamplerDataset::new(dataset, options))
    };
    let train = loader(AgNewsDataset::new("train"), 25_000);
    let valid = loader(AgNewsDataset::new("test"), 2_500);
    let optimizer = AdamConfig::new().with_weight_decay(Some(WeightDecayConfig::new(5e-5)));
    let schedule = NoamLrSchedulerConfig::new(1e-2)
        .with_warmup_steps(1000)
        .with_model_size(128);
    SupervisedTraining::new("artifacts", train, valid)
        .renderer(Box::new(crate::progress::Reporter))
        .metrics((LossMetric::new(), AccuracyMetric::new()))
        .num_epochs(1)
        .launch(Learner::new(
            model,
            optimizer.init(),
            schedule.init().unwrap(),
        ));
}
