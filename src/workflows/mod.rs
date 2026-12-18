pub mod examples;

#[derive(clap::Subcommand)]
pub enum Workflow {
    /// Exercise Burn's own training examples and write per-example QA results.
    Examples(examples::Check),
}
