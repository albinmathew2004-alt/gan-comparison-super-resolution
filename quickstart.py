"""Quick start script for GAN comparison project"""

import os
import sys

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from main import GANComparison
import config

print("=" * 100)
print("GAN COMPARISON PROJECT - SUPER RESOLUTION".center(100))
print("Comparing SRGAN, WGAN, DCGAN, and Basic GAN".center(100))
print("=" * 100)

if os.environ.get("QUICK_TRAIN", "0") == "1":
    print("[Quick mode] QUICK_TRAIN=1")
if os.environ.get("DUMMY_DATASET", "0") == "1":
    print("[Quick mode] DUMMY_DATASET=1 (no Kaggle downloads)")

# Configuration info
print("\nPROJECT CONFIGURATION:")
print("-" * 50)
print(f"  Device: {config.DEVICE}")
print(f"  Batch Size: {config.BATCH_SIZE}")
print(f"  Number of Epochs: {config.NUM_EPOCHS}")
print(f"  LR Size: {config.LR_SIZE}")
print(f"  HR Size: {config.HR_SIZE}")
print(f"  Upscaling Factor: {config.UPSCALING_FACTOR}x")
print(f"  Checkpoint Directory: {config.CHECKPOINT_DIR}")
print(f"  Output Directory: {config.OUTPUT_DIR}")

# Display models to train
print("\nMODELS TO TRAIN:")
print("-" * 50)
models_to_train = []
if config.TRAIN_SRGAN:
    models_to_train.append("- SRGAN (Super-Resolution GAN)")
if config.TRAIN_WGAN:
    models_to_train.append("- WGAN (Wasserstein GAN)")
if config.TRAIN_DCGAN:
    models_to_train.append("- DCGAN (Deep Convolutional GAN)")
if config.TRAIN_BASIC_GAN:
    models_to_train.append("- Basic GAN")

for model in models_to_train:
    print(f"  {model}")

# Start training
print("\n" + "="*100)
print("STARTING TRAINING...")
print("="*100)

try:
    comparison = GANComparison(device=config.DEVICE)
    results = comparison.run(num_epochs=config.NUM_EPOCHS)
    
    print("\n" + "="*100)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*100)
    print(f"\nResults saved to: {config.OUTPUT_DIR}")
    print(f"Checkpoints saved to: {config.CHECKPOINT_DIR}")
    
except Exception as e:
    print(f"\nERROR: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
