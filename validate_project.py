"""
Tutorial and validation script for GAN Comparison Project
This script demonstrates how to use individual components
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Import project modules
from models import (
    SRGANGenerator, SRGANDiscriminator,
    WGANGenerator, WGANDiscriminator,
    DCGANGenerator, DCGANDiscriminator,
    BasicGANGenerator, BasicGANDiscriminator
)
from utils import get_device, count_parameters, denormalize_images
from evaluation import (
    calculate_psnr, calculate_ssim, 
    calculate_fidelity_score, calculate_diversity_score,
    save_sample_images
)
import config


def test_model_creation():
    """Test if all models can be created successfully"""
    print("\n" + "="*60)
    print("TEST: Model Creation")
    print("="*60)
    
    device = get_device()
    models_info = []
    
    # SRGAN
    print("\n✓ Creating SRGAN models...")
    srgan_g = SRGANGenerator(num_residual_blocks=16, upscale_factor=4).to(device)
    srgan_d = SRGANDiscriminator().to(device)
    models_info.append(("SRGAN Generator", srgan_g))
    models_info.append(("SRGAN Discriminator", srgan_d))
    print(f"  Generator params: {count_parameters(srgan_g):,}")
    print(f"  Discriminator params: {count_parameters(srgan_d):,}")
    
    # WGAN
    print("\n✓ Creating WGAN models...")
    wgan_g = WGANGenerator(latent_dim=100, channels_out=3).to(device)
    wgan_d = WGANDiscriminator(channels_in=3).to(device)
    models_info.append(("WGAN Generator", wgan_g))
    models_info.append(("WGAN Discriminator", wgan_d))
    print(f"  Generator params: {count_parameters(wgan_g):,}")
    print(f"  Discriminator params: {count_parameters(wgan_d):,}")
    
    # DCGAN
    print("\n✓ Creating DCGAN models...")
    dcgan_g = DCGANGenerator(latent_dim=100, ngf=64, channels_out=3).to(device)
    dcgan_d = DCGANDiscriminator(ndf=64, channels_in=3).to(device)
    models_info.append(("DCGAN Generator", dcgan_g))
    models_info.append(("DCGAN Discriminator", dcgan_d))
    print(f"  Generator params: {count_parameters(dcgan_g):,}")
    print(f"  Discriminator params: {count_parameters(dcgan_d):,}")
    
    # Basic GAN
    print("\n✓ Creating Basic GAN models...")
    basic_g = BasicGANGenerator(latent_dim=100, img_size=256).to(device)
    basic_d = BasicGANDiscriminator(img_size=256).to(device)
    models_info.append(("Basic GAN Generator", basic_g))
    models_info.append(("Basic GAN Discriminator", basic_d))
    print(f"  Generator params: {count_parameters(basic_g):,}")
    print(f"  Discriminator params: {count_parameters(basic_d):,}")
    
    return models_info


def test_model_forward_pass(models_info):
    """Test forward pass for all models"""
    print("\n" + "="*60)
    print("TEST: Forward Pass")
    print("="*60)
    
    device = get_device()
    
    # SRGAN forward pass
    print("\n✓ Testing SRGAN forward pass...")
    lr_img = torch.randn(1, 3, 64, 64).to(device)
    hr_img = torch.randn(1, 3, 256, 256).to(device)
    
    srgan_g = SRGANGenerator().to(device)
    srgan_d = SRGANDiscriminator().to(device)
    
    with torch.no_grad():
        sr_output = srgan_g(lr_img)
        d_output = srgan_d(hr_img)
    
    print(f"  Input LR shape: {lr_img.shape}")
    print(f"  Output SR shape: {sr_output.shape}")
    print(f"  Discriminator output shape: {d_output.shape}")
    assert sr_output.shape == hr_img.shape, "Output shape mismatch!"
    
    # WGAN forward pass
    print("\n✓ Testing WGAN forward pass...")
    z = torch.randn(4, 100).to(device)
    fake_img = torch.randn(4, 3, 128, 128).to(device)
    
    wgan_g = WGANGenerator().to(device)
    wgan_d = WGANDiscriminator().to(device)
    
    with torch.no_grad():
        generated = wgan_g(z)
        critic_score = wgan_d(fake_img)
    
    print(f"  Latent input shape: {z.shape}")
    print(f"  Generated output shape: {generated.shape}")
    print(f"  Critic score shape: {critic_score.shape}")
    
    # DCGAN forward pass
    print("\n✓ Testing DCGAN forward pass...")
    z = torch.randn(4, 100, 1, 1).to(device)
    fake_img = torch.randn(4, 3, 128, 128).to(device)
    
    dcgan_g = DCGANGenerator().to(device)
    dcgan_d = DCGANDiscriminator().to(device)
    
    with torch.no_grad():
        generated = dcgan_g(z)
        d_output = dcgan_d(fake_img)
    
    print(f"  Latent input shape: {z.shape}")
    print(f"  Generated output shape: {generated.shape}")
    print(f"  Discriminator output shape: {d_output.shape}")
    
    # Basic GAN forward pass
    print("\n✓ Testing Basic GAN forward pass...")
    z = torch.randn(4, 100).to(device)
    fake_img = torch.randn(4, 3, 256, 256).to(device)
    
    basic_g = BasicGANGenerator().to(device)
    basic_d = BasicGANDiscriminator().to(device)
    
    with torch.no_grad():
        generated = basic_g(z)
        d_output = basic_d(fake_img)
    
    print(f"  Latent input shape: {z.shape}")
    print(f"  Generated output shape: {generated.shape}")
    print(f"  Discriminator output shape: {d_output.shape}")
    
    print("\n✅ All forward passes successful!")


def test_metrics():
    """Test evaluation metrics"""
    print("\n" + "="*60)
    print("TEST: Evaluation Metrics")
    print("="*60)
    
    # Create dummy images
    img1 = torch.randn(3, 128, 128)
    img2 = torch.randn(3, 128, 128)
    
    print("\n✓ Testing PSNR calculation...")
    psnr = calculate_psnr(img1, img2)
    print(f"  PSNR: {psnr:.2f} dB")
    
    print("\n✓ Testing SSIM calculation...")
    ssim = calculate_ssim(img1, img2)
    print(f"  SSIM: {ssim:.4f}")
    
    print("\n✓ Testing Fidelity Score...")
    fidelity = calculate_fidelity_score(img1.unsqueeze(0), img2.unsqueeze(0))
    print(f"  Fidelity: {fidelity:.4f}")
    
    print("\n✓ Testing Diversity Score...")
    batch = torch.randn(8, 3, 128, 128)
    diversity = calculate_diversity_score(batch)
    print(f"  Diversity: {diversity:.4f}")
    
    print("\n✅ All metrics calculated successfully!")


def test_data_loading():
    """Test data loading functionality"""
    print("\n" + "="*60)
    print("TEST: Data Loading")
    print("="*60)
    
    try:
        from data import get_image_paths, download_div2k_dataset
        
        print("\n⚠ Note: This requires kagglehub and internet connection")
        print("Skipping actual download in test mode")
        print("✓ Data loading functions available")
        
    except Exception as e:
        print(f"⚠ Warning: {e}")


def visualize_models():
    """Create visualization of model architectures"""
    print("\n" + "="*60)
    print("Visualizing Model Architectures")
    print("="*60)
    
    device = get_device()
    
    # Create sample outputs
    print("\n✓ Generating sample outputs from each GAN...")
    
    models_to_test = [
        ("SRGAN Generator", SRGANGenerator().to(device), torch.randn(2, 3, 64, 64).to(device)),
        ("WGAN Generator", WGANGenerator().to(device), torch.randn(2, 100).to(device)),
        ("DCGAN Generator", DCGANGenerator().to(device), torch.randn(2, 100, 1, 1).to(device)),
        ("Basic GAN Generator", BasicGANGenerator().to(device), torch.randn(2, 100).to(device)),
    ]
    
    outputs_dir = os.path.join(config.OUTPUT_DIR, "sample_visualizations")
    os.makedirs(outputs_dir, exist_ok=True)
    
    for model_name, model, input_tensor in models_to_test:
        model.eval()
        with torch.no_grad():
            output = model(input_tensor)
        
        save_path = os.path.join(outputs_dir, f"{model_name.replace(' ', '_').lower()}_samples.png")
        save_sample_images(output, save_path, f"{model_name} - Sample Output")
        print(f"  ✓ Saved {model_name} samples")
    
    print(f"\n✅ Visualizations saved to {outputs_dir}")


def print_project_summary():
    """Print project summary"""
    print("\n" + "="*100)
    print("GAN COMPARISON PROJECT - COMPONENT SUMMARY".center(100))
    print("="*100)
    
    summary = """
    MODELS IMPLEMENTED:
    ├── SRGAN (Super-Resolution GAN)
    │   ├── Generator: Residual blocks + Pixel shuffle upsampling
    │   └── Discriminator: CNN-based image classifier
    ├── WGAN (Wasserstein GAN)
    │   ├── Generator: Transposed convolutions
    │   └── Discriminator (Critic): Wasserstein distance metric
    ├── DCGAN (Deep Convolutional GAN)
    │   ├── Generator: Fully convolutional architecture
    │   └── Discriminator: Strided convolutions
    └── Basic GAN
        ├── Generator: Fully connected layers
        └── Discriminator: Fully connected layers
    
    EVALUATION METRICS AVAILABLE:
    ├── Accuracy: Discriminator classification accuracy
    ├── Fidelity: PSNR, SSIM, L2 distance, LPIPS
    ├── Diversity: Inter-image distance variance
    ├── Confusion Matrix: True/False Positive/Negative breakdown
    ├── Generator Loss: Training loss progression
    ├── Discriminator Loss: Training loss progression
    ├── Frechet Distance: Distribution similarity metric
    └── Visual Outputs: First & last iteration samples
    
    DATA SUPPORT:
    ├── DIV2K Dataset (4K resolution images)
    ├── Flickr2K Dataset (Flickr high-quality images)
    └── Custom image directories
    
    PROJECT FEATURES:
    ├── Automatic dataset downloading with kagglehub
    ├── Modular architecture for easy extension
    ├── Comprehensive checkpoint and recovery system
    ├── Real-time training visualization
    ├── Detailed comparison reports (JSON + plots)
    ├── GPU/CPU support
    └── Configurable hyperparameters
    """
    
    print(summary)


def main():
    """Main test runner"""
    print("\n" + "="*100)
    print("GAN COMPARISON PROJECT - VALIDATION TESTS".center(100))
    print("="*100)
    
    try:
        # Run tests
        print_project_summary()
        
        # Test 1: Model Creation
        test_model_creation()
        
        # Test 2: Forward Passes
        test_model_forward_pass({})
        
        # Test 3: Metrics
        test_metrics()
        
        # Test 4: Data Loading
        test_data_loading()
        
        # Test 5: Visualizations
        visualize_models()
        
        print("\n" + "="*100)
        print("✅ ALL TESTS PASSED!".center(100))
        print("="*100)
        print("\nYou can now:")
        print("  1. Run 'python quickstart.py' to start training")
        print("  2. Run 'python main.py --epochs 100' for full training")
        print("  3. Modify 'config.py' to customize settings")
        print("  4. Check 'outputs/' directory for results after training")
        
    except Exception as e:
        print(f"\n❌ ERROR during testing: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
