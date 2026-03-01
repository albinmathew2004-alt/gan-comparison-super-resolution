"""Initialize evaluation module"""
from .metrics import (
    MetricsTracker,
    calculate_psnr, calculate_ssim, calculate_fidelity_score,
    calculate_diversity_score, calculate_frechet_distance,
    calculate_confusion_matrix, calculate_accuracy,
    plot_comparison, plot_loss_curves, plot_confusion_matrices,
    plot_metrics_comparison, save_sample_images
)

__all__ = [
    'MetricsTracker',
    'calculate_psnr', 'calculate_ssim', 'calculate_fidelity_score',
    'calculate_diversity_score', 'calculate_frechet_distance',
    'calculate_confusion_matrix', 'calculate_accuracy',
    'plot_comparison', 'plot_loss_curves', 'plot_confusion_matrices',
    'plot_metrics_comparison', 'save_sample_images'
]
