"""
Inference script for upscaling images using trained SRGAN model
Usage: python inference.py --input path/to/image.jpg --output path/to/output.jpg
"""

import torch
import argparse
from PIL import Image
import torchvision.transforms as transforms
import os

from models import SRGANGenerator
from utils import get_device
import config


def load_model(checkpoint_path, device):
    """Load trained SRGAN generator"""
    generator = SRGANGenerator(num_residual_blocks=16, upscale_factor=4)
    
    # Load the latest checkpoint
    if os.path.isfile(checkpoint_path):
        print(f"Loading model from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # Handle different checkpoint formats
        if isinstance(checkpoint, dict) and 'generator' in checkpoint:
            generator.load_state_dict(checkpoint['generator'])
        elif isinstance(checkpoint, dict) and 'models' in checkpoint:
            generator.load_state_dict(checkpoint['models']['generator'])
        else:
            generator.load_state_dict(checkpoint)
        
        generator.to(device)
        generator.eval()
        print("Model loaded successfully!")
    else:
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
    
    return generator


def preprocess_image(image_path, target_size=None):
    """Load and preprocess image for inference"""
    image = Image.open(image_path).convert('RGB')
    
    # Optionally resize to target size (must be divisible by upscale factor)
    if target_size:
        image = image.resize((target_size, target_size), Image.BICUBIC)
    
    # Convert to tensor and normalize to [-1, 1]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    image_tensor = transform(image).unsqueeze(0)  # Add batch dimension
    return image_tensor, image.size


def postprocess_image(tensor):
    """Convert output tensor to PIL Image"""
    # Denormalize from [-1, 1] to [0, 1]
    tensor = tensor.squeeze(0).cpu().clamp(-1, 1)
    tensor = (tensor + 1) / 2
    
    # Convert to PIL Image
    transform = transforms.ToPILImage()
    image = transform(tensor)
    return image


def upscale_image(model, image_path, output_path, device, input_size=None):
    """Upscale a single image"""
    # Load and preprocess
    lr_tensor, original_size = preprocess_image(image_path, input_size)
    lr_tensor = lr_tensor.to(device)
    
    print(f"Input image size: {lr_tensor.shape}")
    
    # Generate high-resolution image
    with torch.no_grad():
        sr_tensor = model(lr_tensor)
    
    print(f"Output image size: {sr_tensor.shape}")
    
    # Postprocess and save
    sr_image = postprocess_image(sr_tensor)
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    
    sr_image.save(output_path)
    print(f"Super-resolved image saved to {output_path}")
    print(f"Upscaled from {lr_tensor.shape[2:]} to {sr_image.size[::-1]}")
    
    return sr_image


def main():
    parser = argparse.ArgumentParser(description='Upscale images using trained SRGAN')
    parser.add_argument('--input', '-i', type=str, required=True, 
                        help='Path to input low-resolution image')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='Path to output high-resolution image (default: input_sr.jpg)')
    parser.add_argument('--checkpoint', '-c', type=str, 
                        default='checkpoints/srgan/epoch_100.pth',  # Use the best checkpoint
                        help='Path to model checkpoint')
    parser.add_argument('--input-size', type=int, default=None,
                        help='Resize input to this size (must be divisible by 4)')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device to use (cuda or cpu)')
    
    args = parser.parse_args()
    
    # Set output path if not provided
    if args.output is None:
        input_dir = os.path.dirname(args.input)
        input_name = os.path.splitext(os.path.basename(args.input))[0]
        args.output = os.path.join(input_dir if input_dir else '.', 
                                   f'{input_name}_upscaled.png')
    
    # Load model
    device = args.device if torch.cuda.is_available() or args.device == 'cpu' else 'cpu'
    device = torch.device(device)
    print(f"Using device: {device}")
    
    model = load_model(args.checkpoint, device)
    
    # Upscale image
    upscale_image(model, args.input, args.output, device, args.input_size)
    
    print("\n✓ Done!")


if __name__ == "__main__":
    main()
