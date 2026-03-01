"""Evaluation metrics for GAN comparison"""

import torch
import torch.nn as nn
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import os
from pathlib import Path


class MetricsTracker:
    """Track metrics during training"""
    def __init__(self, model_name):
        self.model_name = model_name
        self.g_losses = []
        self.d_losses = []
        self.eval_metrics = {}
        self.first_iter_images = None
        self.last_iter_images = None
        
    def add_generator_loss(self, loss):
        self.g_losses.append(loss)
        
    def add_discriminator_loss(self, loss):
        self.d_losses.append(loss)
        
    def add_eval_metrics(self, metrics_dict):
        for key, value in metrics_dict.items():
            if key not in self.eval_metrics:
                self.eval_metrics[key] = []
            self.eval_metrics[key].append(value)
    
    def set_first_iter_images(self, images):
        self.first_iter_images = images
        
    def set_last_iter_images(self, images):
        self.last_iter_images = images
    
    def get_summary(self):
        """Get summary statistics"""
        summary = {
            'model': self.model_name,
            'avg_g_loss': np.mean(self.g_losses) if self.g_losses else 0,
            'avg_d_loss': np.mean(self.d_losses) if self.d_losses else 0,
        }
        
        for key, values in self.eval_metrics.items():
            summary[f'avg_{key}'] = np.mean(values)
            summary[f'std_{key}'] = np.std(values)
            
        return summary


def calculate_psnr(img1, img2):
    """
    Calculate Peak Signal-to-Noise Ratio (PSNR)
    Higher is better (typical range 20-40 dB)
    """
    img1 = img1.cpu().detach().numpy() if isinstance(img1, torch.Tensor) else img1
    img2 = img2.cpu().detach().numpy() if isinstance(img2, torch.Tensor) else img2
    
    # Normalize to [0, 1]
    img1 = (img1 + 1) / 2
    img2 = (img2 + 1) / 2
    img1 = np.clip(img1, 0, 1)
    img2 = np.clip(img2, 0, 1)
    
    return peak_signal_noise_ratio(img2, img1, data_range=1.0)


def calculate_ssim(img1, img2):
    """
    Calculate Structural Similarity Index (SSIM)
    Range: [-1, 1], higher is better
    """
    img1 = img1.cpu().detach().numpy() if isinstance(img1, torch.Tensor) else img1
    img2 = img2.cpu().detach().numpy() if isinstance(img2, torch.Tensor) else img2
    
    # Normalize to [0, 1]
    img1 = (img1 + 1) / 2
    img2 = (img2 + 1) / 2
    img1 = np.clip(img1, 0, 1)
    img2 = np.clip(img2, 0, 1)
    
    # Convert to grayscale for SSIM calculation
    img1_gray = np.dot(img1[...,:3], [0.2989, 0.5870, 0.1140])
    img2_gray = np.dot(img2[...,:3], [0.2989, 0.5870, 0.1140])
    
    # Determine window size based on image size
    win_size = min(7, img1_gray.shape[0], img1_gray.shape[1])
    if win_size % 2 == 0:
        win_size -= 1
    if win_size < 3:
        win_size = 3
    
    return structural_similarity(img1_gray, img2_gray, data_range=1.0, win_size=win_size)


def calculate_fidelity_score(real_images, generated_images):
    """
    Calculate fidelity (quality) score using LPIPS-like approach
    Uses L2 distance in feature space
    """
    # Simple L2 distance as fidelity metric (lower is better)
    real = real_images.view(real_images.size(0), -1)
    gen = generated_images.view(generated_images.size(0), -1)
    
    fidelity = torch.mean(torch.norm(real - gen, p=2, dim=1))
    return fidelity.item()


def calculate_diversity_score(generated_images):
    """
    Calculate diversity score (Inception Score approximation)
    Higher diversity means more varied generated images
    """
    if generated_images.shape[0] < 2:
        return 0.0
    
    # Calculate pairwise distances between generated images
    batch = generated_images.view(generated_images.size(0), -1)
    distances = torch.cdist(batch, batch, p=2)
    
    # Average pairwise distance (higher is more diverse)
    diversity = torch.mean(distances[~torch.eye(distances.shape[0], dtype=torch.bool)])
    return diversity.item()


def calculate_frechet_distance(real_images, generated_images):
    """
    Calculate Frechet Distance (approximation of FID using spatial statistics)
    """
    real = real_images.view(real_images.size(0), -1).cpu().numpy()
    gen = generated_images.view(generated_images.size(0), -1).cpu().numpy()
    
    mu_real = np.mean(real, axis=0)
    mu_gen = np.mean(gen, axis=0)
    
    sigma_real = np.cov(real.T)
    sigma_gen = np.cov(gen.T)
    
    # Calculate Frechet distance
    diff = mu_real - mu_gen
    frechet = np.sum(diff ** 2) + np.trace(sigma_real + sigma_gen - 2 * 
                                           np.linalg.sqrtm(sigma_real @ sigma_gen).real)
    
    return frechet


def calculate_confusion_matrix(predictions, targets, threshold=0.5):
    """
    Calculate confusion matrix for discriminator predictions
    Useful for analyzing discriminator performance
    """
    predictions = (predictions > threshold).cpu().numpy().astype(int).flatten()
    targets = targets.cpu().numpy().astype(int).flatten()
    
    cm = confusion_matrix(targets, predictions)
    return cm


def calculate_accuracy(predictions, targets, threshold=0.5):
    """Calculate accuracy from predictions"""
    correct = ((predictions > threshold).int() == targets.int()).float().mean()
    return correct.item()


def plot_comparison(real_images, generated_images, save_path=None, title=""):
    """
    Plot real vs generated images side by side
    """
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    fig.suptitle(title, fontsize=16)
    
    for i in range(4):
        if i < real_images.shape[0]:
            img_real = real_images[i].cpu().detach()
            img_real = (img_real + 1) / 2
            img_real = torch.clamp(img_real, 0, 1)
            img_real = img_real.permute(1, 2, 0).numpy()
            
            axes[0, i].imshow(img_real)
            axes[0, i].set_title(f"Real {i+1}")
            axes[0, i].axis('off')
        
        if i < generated_images.shape[0]:
            img_gen = generated_images[i].cpu().detach()
            img_gen = (img_gen + 1) / 2
            img_gen = torch.clamp(img_gen, 0, 1)
            img_gen = img_gen.permute(1, 2, 0).numpy()
            
            axes[1, i].imshow(img_gen)
            axes[1, i].set_title(f"Generated {i+1}")
            axes[1, i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.close()


def plot_loss_curves(g_losses, d_losses, save_path=None, title=""):
    """
    Plot generator and discriminator loss curves
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(g_losses, 'b-', label='Generator Loss', linewidth=2)
    ax.plot(d_losses, 'r-', label='Discriminator Loss', linewidth=2)
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.close()


def plot_confusion_matrices(cms, model_names, save_path=None):
    """
    Plot confusion matrices for different models
    """
    n_models = len(cms)
    fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 4))
    
    if n_models == 1:
        axes = [axes]
    
    for idx, (cm, name) in enumerate(zip(cms, model_names)):
        im = axes[idx].imshow(cm, interpolation='nearest', cmap='Blues')
        axes[idx].set_title(f'{name}', fontsize=12)
        axes[idx].set_ylabel('True Label', fontsize=11)
        axes[idx].set_xlabel('Predicted Label', fontsize=11)
        
        # Add text annotations
        thresh = cm.max() / 2.
        for i, j in np.ndindex(cm.shape):
            axes[idx].text(j, i, format(cm[i, j], 'd'),
                         horizontalalignment="center",
                         color="white" if cm[i, j] > thresh else "black",
                         fontsize=14)
        
        axes[idx].set_xticks([0, 1])
        axes[idx].set_yticks([0, 1])
        axes[idx].set_xticklabels(['Fake', 'Real'])
        axes[idx].set_yticklabels(['Fake', 'Real'])
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.close()


def plot_metrics_comparison(all_metrics, save_path=None):
    """
    Plot comparison of all metrics across models
    """
    model_names = [m['model'] for m in all_metrics]
    
    metrics_to_plot = ['avg_g_loss', 'avg_d_loss']
    
    fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(12, 4))
    
    for idx, metric in enumerate(metrics_to_plot):
        values = [m[metric] for m in all_metrics]
        axes[idx].bar(model_names, values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
        axes[idx].set_title(metric.replace('avg_', '').replace('_', ' ').title(), fontsize=12)
        axes[idx].set_ylabel('Value', fontsize=11)
        axes[idx].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.close()


def save_sample_images(images, save_path, batch_name="samples"):
    """Save sample generated images"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    n_samples = min(8, images.shape[0])
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    
    for i in range(n_samples):
        row = i // 4
        col = i % 4
        
        img = images[i].cpu().detach()
        img = (img + 1) / 2
        img = torch.clamp(img, 0, 1)
        img = img.permute(1, 2, 0).numpy()
        
        axes[row, col].imshow(img)
        axes[row, col].set_title(f'Sample {i+1}')
        axes[row, col].axis('off')
    
    plt.suptitle(batch_name)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
