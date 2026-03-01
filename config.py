"""Configuration file for GAN comparison project"""

import os

try:
    import torch
except Exception:
    torch = None

# General settings
PROJECT_NAME = "GAN Comparison for Super-Resolution"

# Device setting - set to "cpu" since CUDA is not available
DEVICE = "cpu"
SEED = 42

# Dataset settings
DATASETS_DIR = "./datasets"
DIV2K_DATASET = "sharansmenon/div2k"
FLICKR2K_DATASET = "daehoyang/flickr2k"
DATASET_NAME = os.environ.get("DATASET_NAME", "div2k")  # div2k|flickr2k|both - using div2k for reliability
TRAIN_TEST_SPLIT = 0.8

# Image settings
LR_SIZE = 32  # Low resolution size
HR_SIZE = 128  # High resolution size (4x upscaling)
IMAGE_CHANNELS = 3
UPSCALING_FACTOR = 4

# Training settings
BATCH_SIZE = 16
NUM_WORKERS = 4
LEARNING_RATE_G = 2e-4
LEARNING_RATE_D = 2e-4
NUM_EPOCHS = 100
CHECKPOINT_INTERVAL = 10  # Save checkpoint every N epochs

# Optional dataset limiting (useful for quick runs)
MAX_IMAGES = int(os.environ.get("MAX_IMAGES", "2000"))  # Limit to 2000 images for manageable training time

# Quick training mode (fast sanity check)
if os.environ.get("QUICK_TRAIN", "0") == "1":
    NUM_EPOCHS = int(os.environ.get("QUICK_EPOCHS", "1"))
    BATCH_SIZE = int(os.environ.get("QUICK_BATCH", "2"))
    NUM_WORKERS = 0
    CHECKPOINT_INTERVAL = 1
    # Keep sizes consistent across all models in this repo
    HR_SIZE = int(os.environ.get("QUICK_HR", str(HR_SIZE)))
    LR_SIZE = HR_SIZE // UPSCALING_FACTOR

# Set to 1 to avoid Kaggle downloads and train on random tensors (pipeline smoke-test)
DUMMY_DATASET = os.environ.get("DUMMY_DATASET", "0") == "1"

# Model training flags (set to True to train each model)
TRAIN_SRGAN = True
TRAIN_WGAN = True
TRAIN_DCGAN = True
TRAIN_BASIC_GAN = True

# Loss weights for SRGAN
CONTENT_LOSS_WEIGHT = 1.0
ADVERSARIAL_LOSS_WEIGHT = 0.001
PERCEPTUAL_LOSS_WEIGHT = 0.006

# Evaluation settings
NUM_EVAL_SAMPLES = 100  # Number of samples for evaluation
EVAL_METRICS = ["psnr", "ssim", "lpips", "fid", "frechet_distances"]

# Output directories
CHECKPOINT_DIR = "./checkpoints"
OUTPUT_DIR = "./outputs"
LOG_DIR = "./logs"

# Create directories if they don't exist
for directory in [CHECKPOINT_DIR, OUTPUT_DIR, LOG_DIR, DATASETS_DIR]:
    os.makedirs(directory, exist_ok=True)

# GAN specific configurations
GAN_CONFIGS = {
    "srgan": {
        "name": "SRGAN (Super-Resolution GAN)",
        "generator_blocks": 16,
        "residual_blocks": 5,
        "checkpoint_path": os.path.join(CHECKPOINT_DIR, "srgan.pth")
    },
    "wgan": {
        "name": "WGAN (Wasserstein GAN)",
        "checkpoint_path": os.path.join(CHECKPOINT_DIR, "wgan.pth"),
        "weight_clip": 0.01,
    },
    "dcgan": {
        "name": "DCGAN (Deep Convolutional GAN)",
        "checkpoint_path": os.path.join(CHECKPOINT_DIR, "dcgan.pth"),
        "ndf": 64,  # Number of discriminator filters
        "ngf": 64,  # Number of generator filters
    },
    "basic_gan": {
        "name": "Basic GAN",
        "checkpoint_path": os.path.join(CHECKPOINT_DIR, "basic_gan.pth"),
    }
}
