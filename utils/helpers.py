"""Utility functions for the GAN project"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os


def denormalize_images(images, mean=0.5, std=0.5):
    """
    Denormalize images from [-1, 1] to [0, 1]
    """
    images = images * std + mean
    return torch.clamp(images, 0, 1)


def normalize_images(images):
    """Normalize images to [-1, 1]"""
    return 2 * images - 1


def tensor_to_image(tensor):
    """Convert tensor to PIL Image"""
    tensor = tensor.cpu().detach()
    if tensor.dim() == 4:  # Batch
        tensor = tensor[0]
    
    tensor = denormalize_images(tensor)
    tensor = (tensor * 255).byte()
    
    if tensor.shape[0] == 3:
        tensor = tensor.permute(1, 2, 0)
    
    image = Image.fromarray(tensor.numpy())
    return image


def save_image_tensor(tensor, filepath):
    """Save tensor as image"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    image = tensor_to_image(tensor)
    image.save(filepath)


def load_image(image_path, size=None):
    """Load image from path"""
    image = Image.open(image_path).convert('RGB')
    if size:
        image = image.resize((size, size), Image.Resampling.LANCZOS)
    
    tensor = torch.from_numpy(np.array(image)).float() / 255.0
    tensor = tensor.permute(2, 0, 1)
    tensor = normalize_images(tensor)
    
    return tensor


def create_grid_image(images, n_cols=4):
    """Create grid of images"""
    n_images = images.shape[0]
    n_rows = (n_images + n_cols - 1) // n_cols
    
    img_size = images.shape[-1]
    grid = torch.zeros(3, img_size * n_rows, img_size * n_cols)
    
    for idx in range(n_images):
        row = idx // n_cols
        col = idx % n_cols
        grid[:, row*img_size:(row+1)*img_size, col*img_size:(col+1)*img_size] = images[idx]
    
    return grid


def get_device():
    """Get device (cuda or cpu)"""
    # Force CPU since CUDA is not properly compiled
    return 'cpu'


def count_parameters(model):
    """Count number of trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def freeze_model(model):
    """Freeze model parameters"""
    for param in model.parameters():
        param.requires_grad = False


def unfreeze_model(model):
    """Unfreeze model parameters"""
    for param in model.parameters():
        param.requires_grad = True


def get_lr_schedule(optimizer, epoch, initial_lr, decay_epoch):
    """Learning rate schedule"""
    if epoch >= decay_epoch:
        lr = initial_lr * (0.1 ** ((epoch - decay_epoch) // decay_epoch))
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr


class Logger:
    """Logger for training metrics"""
    def __init__(self, log_file=None):
        self.log_file = log_file
        self.metrics = {}
    
    def log(self, key, value, epoch=None):
        """Log a metric"""
        if key not in self.metrics:
            self.metrics[key] = []
        self.metrics[key].append(value)
        
        if self.log_file:
            with open(self.log_file, 'a') as f:
                if epoch is not None:
                    f.write(f"Epoch {epoch}: {key}={value}\n")
                else:
                    f.write(f"{key}={value}\n")
    
    def get_metric(self, key):
        """Get metric history"""
        return self.metrics.get(key, [])
    
    def plot_metrics(self, keys, save_path=None):
        """Plot metrics"""
        fig, axes = plt.subplots(1, len(keys), figsize=(5*len(keys), 4))
        if len(keys) == 1:
            axes = [axes]
        
        for idx, key in enumerate(keys):
            if key in self.metrics:
                axes[idx].plot(self.metrics[key])
                axes[idx].set_title(key)
                axes[idx].set_xlabel('Step')
                axes[idx].set_ylabel('Value')
                axes[idx].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path)
        
        plt.close()


def interpolate_latent_space(z1, z2, steps=10):
    """Interpolate between two latent vectors"""
    interpolations = []
    for i in range(steps):
        alpha = i / (steps - 1)
        z = (1 - alpha) * z1 + alpha * z2
        interpolations.append(z)
    
    return torch.stack(interpolations)


def save_comparison_image(real_img, sr_img, save_path):
    """Save comparison between real and super-resolved image"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    real = denormalize_images(real_img).permute(1, 2, 0).cpu().numpy()
    sr = denormalize_images(sr_img).permute(1, 2, 0).cpu().numpy()
    
    axes[0].imshow(real)
    axes[0].set_title('Ground Truth')
    axes[0].axis('off')
    
    axes[1].imshow(sr)
    axes[1].set_title('Super-Resolved')
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
