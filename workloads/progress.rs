//! Keep the progress event stable across changes to Burn's human-facing renderer.
#[cfg(progress_snapshot)]
use burn::data::dataloader::Progress;
use burn::train::{
    logger::{EvaluationProgressLogger, TrainingProgressLogger},
    metric::MetricDefinition,
    renderer::{
        EvaluationName, MetricState, MetricsRenderer, MetricsRendererEvaluation,
        MetricsRendererTraining,
    },
};

pub struct Reporter;

impl MetricsRenderer for Reporter {
    fn manual_close(&mut self) {}
    fn register_metric(&mut self, _: MetricDefinition) {}
}

impl MetricsRendererTraining for Reporter {
    fn update_train(&mut self, _: MetricState) {}
    fn update_valid(&mut self, _: MetricState) {}
}

impl MetricsRendererEvaluation for Reporter {
    fn update_test(&mut self, _: EvaluationName, _: MetricState) {}
}

impl TrainingProgressLogger for Reporter {
    fn start(&mut self, _: usize, _: usize, _: Option<usize>, _: Option<&str>) {}
    fn update_epoch(&mut self, _: usize) {}
    fn end(&mut self) {}
    fn log_event_training(&mut self, _: String) {}

    #[cfg(progress_snapshot)]
    fn start_split(&mut self, _: &str, _: &Progress) {}
    #[cfg(progress_snapshot)]
    fn update_split(&mut self, progress: &Progress) {
        println!("pyrobolic-items {}", progress.items_processed);
    }
    #[cfg(progress_snapshot)]
    fn end_split(&mut self, _: &Progress) {}

    #[cfg(not(progress_snapshot))]
    fn start_split(&mut self, _: &str, _: usize) {}
    #[cfg(not(progress_snapshot))]
    fn update_split(&mut self, count: usize) {
        println!("pyrobolic-items {count}");
    }
    #[cfg(not(progress_snapshot))]
    fn end_split(&mut self) {}
}

impl EvaluationProgressLogger for Reporter {
    fn start_global_progress(&mut self, _: usize) {}
    fn end_global_progress(&mut self) {}
    fn log_event_evaluation(&mut self, _: String) {}

    #[cfg(progress_snapshot)]
    fn start_test(&mut self, _: &str, _: &Progress) {}
    #[cfg(progress_snapshot)]
    fn update_test_progress(&mut self, _: &Progress) {}
    #[cfg(progress_snapshot)]
    fn end_test(&mut self, _: &Progress) {}

    #[cfg(not(progress_snapshot))]
    fn start_test(&mut self, _: &str, _: usize) {}
    #[cfg(not(progress_snapshot))]
    fn update_test_progress(&mut self, _: usize) {}
    #[cfg(not(progress_snapshot))]
    fn end_test(&mut self) {}
}
