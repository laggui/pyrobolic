use burn::tensor::Device;

pub const SEED: u64 = 42;

pub fn training_device() -> Device {
    #[cfg(feature = "cuda")]
    let device = Device::cuda(burn::tensor::DeviceIndex::Default);
    #[cfg(feature = "vulkan")]
    let device = Device::vulkan(burn::tensor::DeviceKind::DefaultDevice);
    device.seed(SEED);
    device
}
