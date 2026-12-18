use std::{f32::consts::FRAC_PI_4, sync::Arc};

use burn::{
    data::{
        dataloader::batcher::Batcher,
        dataset::{
            Dataset, DatasetError,
            transform::PartialDataset,
            vision::{MnistDataset, MnistItem},
        },
    },
    prelude::*,
    vision::Transform2D,
};
use rand::{RngExt, SeedableRng, rngs::StdRng};

#[derive(Clone, Debug, Default)]
pub struct MnistBatcher {}

#[derive(Clone, Debug)]
pub struct MnistBatch {
    pub images: Tensor<3>,
    pub targets: Tensor<1, Int>,
}

impl Batcher<MnistItemPrepared, MnistBatch> for MnistBatcher {
    fn batch(&self, items: Vec<MnistItemPrepared>, device: &Device) -> MnistBatch {
        let images = items.iter().map(|item| item.image.clone()).collect();

        let targets = items
            .iter()
            .map(|item| {
                Tensor::<1, Int>::from_data(TensorData::from([item.label as i64]), &Device::flex())
            })
            .collect();

        let images = Tensor::cat(images, 0);
        let images = Tensor::from_data(images.into_data(), device);

        let targets = Tensor::cat(targets, 0);
        let targets = Tensor::from_data(targets.into_data(), device);

        MnistBatch { images, targets }
    }
}

#[derive(Clone, Debug, Copy)]
pub enum Transform {
    Translate,
    Shear,
    Scale,
    Rotation,
}

pub struct AugmentedDigits {
    pub dataset: PartialDataset<Arc<MnistDataset>, MnistItem>,
    pub size: usize,
}

impl Dataset<MnistItemPrepared> for AugmentedDigits {
    fn len(&self) -> usize {
        self.size
    }

    fn get(&self, index: usize) -> Result<MnistItemPrepared, DatasetError> {
        // Index-based sampling keeps data and augmentation independent of worker scheduling.
        let mut rng = StdRng::seed_from_u64(crate::device::SEED ^ index as u64);
        let item = self.dataset.get(rng.random_range(0..self.dataset.len()))?;
        // Match the example's weighting of each nonempty subset by its transform count.
        let selected = rng.random_range(0..4);
        let mut transforms = Vec::with_capacity(4);
        for (i, transform) in [
            Transform::Shear,
            Transform::Scale,
            Transform::Rotation,
            Transform::Translate,
        ]
        .into_iter()
        .enumerate()
        {
            if i == selected || rng.random_bool(0.5) {
                transforms.push(transform);
            }
        }
        Ok(prepare_image(&transforms, item, &mut rng))
    }
}

#[derive(Clone, Debug)]
pub struct MnistItemPrepared {
    image: Tensor<3>,
    label: u8,
}

fn prepare_image(transforms: &[Transform], item: MnistItem, rng: &mut StdRng) -> MnistItemPrepared {
    let data = TensorData::from(item.image);
    let tensor = Tensor::<2>::from_data(data.convert::<f32>(), &Device::flex());
    let tensor = tensor.reshape([1, 28, 28]);

    // Use the mean and standard deviation from the PyTorch MNIST example.
    // https://github.com/pytorch/examples/blob/54f4572509891883a947411fd7239237dd2a39c3/mnist/main.py#L122
    let tensor = ((tensor / 255) - 0.1307) / 0.3081;
    let tensor = if !transforms.is_empty() {
        mangle_image_batch(transforms, tensor, rng)
    } else {
        tensor
    };

    MnistItemPrepared {
        image: tensor,
        label: item.label,
    }
}

fn mangle_image_batch(transforms: &[Transform], images: Tensor<3>, rng: &mut StdRng) -> Tensor<3> {
    let transforms = transforms.iter().map(|transform| match transform {
        Transform::Translate => {
            Transform2D::translation(rng.random_range(-0.2..0.2), rng.random_range(-0.2..0.2))
        }
        Transform::Shear => Transform2D::shear(
            rng.random_range(-0.6..0.6),
            rng.random_range(-0.6..0.6),
            0.0,
            0.0,
        ),
        Transform::Scale => Transform2D::scale(
            rng.random_range(0.6..1.5),
            rng.random_range(0.6..1.5),
            0.0,
            0.0,
        ),
        Transform::Rotation => {
            Transform2D::rotation(rng.random_range(-FRAC_PI_4..FRAC_PI_4), 0.0, 0.0)
        }
    });

    Transform2D::composed(transforms)
        .transform(images.unsqueeze_dim::<4>(1))
        .squeeze_dims::<3>(&[1])
}
