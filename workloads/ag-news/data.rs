use burn::{
    data::{
        dataloader::batcher::Batcher,
        dataset::{
            Dataset, DatasetError, SqliteDataset, source::huggingface::HuggingfaceDatasetLoader,
        },
    },
    nn::attention::{SeqLengthOption, generate_padding_mask},
    prelude::*,
};
use std::sync::Arc;

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Article {
    text: String,
    label: usize,
}

pub struct AgNewsDataset(SqliteDataset<Article>);

impl AgNewsDataset {
    pub fn new(split: &str) -> Self {
        Self(
            HuggingfaceDatasetLoader::new("fancyzhx/ag_news")
                .dataset(split)
                .unwrap(),
        )
    }
}

impl Dataset<Article> for AgNewsDataset {
    fn get(&self, index: usize) -> Result<Article, DatasetError> {
        self.0.get(index).map_err(DatasetError::new)
    }

    fn len(&self) -> usize {
        self.0.len()
    }
}

#[derive(Clone)]
pub struct TextClassificationBatcher {
    pub tokenizer: Arc<tokenizers::Tokenizer>,
    pub seq_length: SeqLengthOption,
}

#[derive(Debug, Clone)]
pub struct TextClassificationTrainingBatch {
    pub tokens: Tensor<2, Int>,
    pub labels: Tensor<1, Int>,
    pub mask_pad: Tensor<2, Bool>,
}

impl Batcher<Article, TextClassificationTrainingBatch> for TextClassificationBatcher {
    fn batch(&self, items: Vec<Article>, device: &Device) -> TextClassificationTrainingBatch {
        let mut tokens_list = Vec::with_capacity(items.len());
        let mut labels_list = Vec::with_capacity(items.len());
        for item in items {
            let tokens = self.tokenizer.encode(item.text.as_str(), true).unwrap();
            tokens_list.push(tokens.get_ids().iter().map(|&t| t as usize).collect());
            labels_list.push(Tensor::from_data(
                TensorData::from([item.label as i64]),
                device,
            ));
        }
        let mask = generate_padding_mask(
            self.tokenizer.token_to_id("[PAD]").unwrap() as usize,
            tokens_list,
            self.seq_length,
            device,
        );
        TextClassificationTrainingBatch {
            tokens: mask.tensor,
            labels: Tensor::cat(labels_list, 0),
            mask_pad: mask.mask,
        }
    }
}
