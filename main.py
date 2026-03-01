"""
Main comparison script for GAN models
Trains and evaluates all 4 GAN architectures on super-resolution task
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import json
from datetime import datetime
import numpy as np

import config
from models import (
    SRGANGenerator, SRGANDiscriminator,
    WGANGenerator, WGANDiscriminator,
    DCGANGenerator, DCGANDiscriminator,
    BasicGANGenerator, BasicGANDiscriminator
)
from data import create_generation_dataloaders, create_sr_dataloaders
from training import SRGANTrainer, WGANTrainer, DCGANTrainer, BasicGANTrainer
from evaluation import (
    MetricsTracker,
    calculate_psnr, calculate_ssim, calculate_fidelity_score,
    calculate_diversity_score, calculate_frechet_distance,
    calculate_confusion_matrix, calculate_accuracy,
    plot_comparison, plot_loss_curves, plot_confusion_matrices,
    plot_metrics_comparison, save_sample_images
)
from utils import get_device, count_parameters, Logger


class GANComparison:
    """Main class for comparing GANs"""
    
    def __init__(self, device=None):
        self.device = device or get_device()
        print(f"Using device: {self.device}")
        
        self.results = {}
        self.metrics_trackers = {}
        
    def train_srgan(self, train_loader, test_loader, num_epochs=100):
        """Train SRGAN"""
        print("\n" + "="*60)
        print("Training SRGAN")
        print("="*60)
        
        generator = SRGANGenerator(num_residual_blocks=16, upscale_factor=4)
        discriminator = SRGANDiscriminator()
        
        print(f"Generator parameters: {count_parameters(generator)}")
        print(f"Discriminator parameters: {count_parameters(discriminator)}")
        
        trainer = SRGANTrainer(generator, discriminator, device=self.device)
        
        optimizer_g = optim.Adam(generator.parameters(), lr=config.LEARNING_RATE_G, betas=(0.9, 0.999))
        optimizer_d = optim.Adam(discriminator.parameters(), lr=config.LEARNING_RATE_D, betas=(0.9, 0.999))
        
        loss_content = nn.L1Loss()
        loss_adversarial = nn.BCEWithLogitsLoss()
        
        metrics_tracker = MetricsTracker("SRGAN")
        self.metrics_trackers["SRGAN"] = metrics_tracker
        
        first_images_saved = False
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            
            # Train
            g_loss, d_loss = trainer.train_epoch(
                train_loader, optimizer_g, optimizer_d,
                loss_content, loss_adversarial,
                content_weight=config.CONTENT_LOSS_WEIGHT,
                adversarial_weight=config.ADVERSARIAL_LOSS_WEIGHT,
                epoch=epoch
            )
            
            metrics_tracker.add_generator_loss(g_loss)
            metrics_tracker.add_discriminator_loss(d_loss)
            
            # Evaluate
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Evaluating...")
                with torch.no_grad():
                    generator.eval()
                    
                    for batch_idx, batch in enumerate(test_loader):
                        if batch_idx >= 5:  # Evaluate on 5 batches
                            break
                        
                        lr = batch['lr'].to(self.device)
                        hr = batch['hr'].to(self.device)
                        sr = generator(lr)
                        
                        # Save first and last iteration images
                        if not first_images_saved:
                            metrics_tracker.set_first_iter_images(sr.cpu())
                            first_images_saved = True
                        
                        metrics_tracker.set_last_iter_images(sr.cpu())
                        
                        # Calculate metrics
                        for i in range(min(4, sr.shape[0])):
                            psnr = calculate_psnr(sr[i], hr[i])
                            ssim = calculate_ssim(sr[i], hr[i])
                            metrics_tracker.add_eval_metrics({
                                'psnr': psnr,
                                'ssim': ssim
                            })
            
            # Save checkpoint
            if (epoch + 1) % config.CHECKPOINT_INTERVAL == 0:
                trainer.save_checkpoint(
                    {'generator': generator, 'discriminator': discriminator},
                    {'optimizer_g': optimizer_g, 'optimizer_d': optimizer_d},
                    epoch,
                    os.path.join(config.CHECKPOINT_DIR, "srgan", f"epoch_{epoch+1}.pth")
                )
        
        # Save final checkpoint
        trainer.save_checkpoint(
            {'generator': generator, 'discriminator': discriminator},
            {'optimizer_g': optimizer_g, 'optimizer_d': optimizer_d},
            num_epochs - 1,
            config.GAN_CONFIGS['srgan']['checkpoint_path']
        )
        
        return metrics_tracker
    
    def train_wgan(self, train_loader, test_loader, num_epochs=100):
        """Train WGAN"""
        print("\n" + "="*60)
        print("Training WGAN")
        print("="*60)
        
        generator = WGANGenerator(latent_dim=100, channels_out=3)
        discriminator = WGANDiscriminator(channels_in=3)
        
        print(f"Generator parameters: {count_parameters(generator)}")
        print(f"Discriminator parameters: {count_parameters(discriminator)}")
        
        trainer = WGANTrainer(generator, discriminator, device=self.device)
        
        optimizer_g = optim.RMSprop(generator.parameters(), lr=0.00005)
        optimizer_d = optim.RMSprop(discriminator.parameters(), lr=0.00005)
        
        metrics_tracker = MetricsTracker("WGAN")
        self.metrics_trackers["WGAN"] = metrics_tracker
        
        first_images_saved = False
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            
            # Train
            g_loss, d_loss = trainer.train_epoch(
                train_loader, optimizer_g, optimizer_d,
                lambda_gp=10, critic_iterations=5, epoch=epoch
            )
            
            metrics_tracker.add_generator_loss(g_loss)
            metrics_tracker.add_discriminator_loss(d_loss)
            
            # Evaluate
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Evaluating...")
                with torch.no_grad():
                    generator.eval()
                    
                    for batch_idx in range(5):
                        z = torch.randn(config.BATCH_SIZE, 100).to(self.device)
                        fake_images = generator(z)
                        
                        if not first_images_saved:
                            metrics_tracker.set_first_iter_images(fake_images.cpu())
                            first_images_saved = True
                        
                        metrics_tracker.set_last_iter_images(fake_images.cpu())
                        
                        # Calculate diversity  
                        diversity = calculate_diversity_score(fake_images)
                        metrics_tracker.add_eval_metrics({'diversity': diversity})
            
            # Save checkpoint
            if (epoch + 1) % config.CHECKPOINT_INTERVAL == 0:
                trainer.save_checkpoint(
                    {'generator': generator, 'discriminator': discriminator},
                    {'optimizer_g': optimizer_g, 'optimizer_d': optimizer_d},
                    epoch,
                    os.path.join(config.CHECKPOINT_DIR, "wgan", f"epoch_{epoch+1}.pth")
                )
        
        # Save final checkpoint
        trainer.save_checkpoint(
            {'generator': generator, 'discriminator': discriminator},
            {'optimizer_g': optimizer_g, 'optimizer_d': optimizer_d},
            num_epochs - 1,
            config.GAN_CONFIGS['wgan']['checkpoint_path']
        )
        
        return metrics_tracker
    
    def train_dcgan(self, train_loader, test_loader, num_epochs=100):
        """Train DCGAN"""
        print("\n" + "="*60)
        print("Training DCGAN")
        print("="*60)
        
        generator = DCGANGenerator(latent_dim=100, ngf=64, channels_out=3)
        discriminator = DCGANDiscriminator(ndf=64, channels_in=3)
        
        print(f"Generator parameters: {count_parameters(generator)}")
        print(f"Discriminator parameters: {count_parameters(discriminator)}")
        
        trainer = DCGANTrainer(generator, discriminator, device=self.device)
        
        optimizer_g = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
        optimizer_d = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
        
        loss_fn = nn.BCELoss()
        
        metrics_tracker = MetricsTracker("DCGAN")
        self.metrics_trackers["DCGAN"] = metrics_tracker
        
        first_images_saved = False
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            
            # Train
            g_loss, d_loss = trainer.train_epoch(
                train_loader, optimizer_g, optimizer_d,
                loss_fn, label_smoothing=0.0, epoch=epoch
            )
            
            metrics_tracker.add_generator_loss(g_loss)
            metrics_tracker.add_discriminator_loss(d_loss)
            
            # Evaluate
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Evaluating...")
                with torch.no_grad():
                    generator.eval()
                    
                    for batch_idx in range(5):
                        z = torch.randn(config.BATCH_SIZE, 100, 1, 1).to(self.device)
                        fake_images = generator(z)
                        
                        if not first_images_saved:
                            metrics_tracker.set_first_iter_images(fake_images.cpu())
                            first_images_saved = True
                        
                        metrics_tracker.set_last_iter_images(fake_images.cpu())
                        
                        # Calculate diversity
                        diversity = calculate_diversity_score(fake_images)
                        metrics_tracker.add_eval_metrics({'diversity': diversity})
            
            # Save checkpoint
            if (epoch + 1) % config.CHECKPOINT_INTERVAL == 0:
                trainer.save_checkpoint(
                    {'generator': generator, 'discriminator': discriminator},
                    {'optimizer_g': optimizer_g, 'optimizer_d': optimizer_d},
                    epoch,
                    os.path.join(config.CHECKPOINT_DIR, "dcgan", f"epoch_{epoch+1}.pth")
                )
        
        # Save final checkpoint
        trainer.save_checkpoint(
            {'generator': generator, 'discriminator': discriminator},
            {'optimizer_g': optimizer_g, 'optimizer_d': optimizer_d},
            num_epochs - 1,
            config.GAN_CONFIGS['dcgan']['checkpoint_path']
        )
        
        return metrics_tracker
    
    def train_basic_gan(self, train_loader, test_loader, num_epochs=100):
        """Train Basic GAN"""
        print("\n" + "="*60)
        print("Training Basic GAN")
        print("="*60)
        
        generator = BasicGANGenerator(latent_dim=100, img_size=config.HR_SIZE)
        discriminator = BasicGANDiscriminator(img_size=config.HR_SIZE)
        
        print(f"Generator parameters: {count_parameters(generator)}")
        print(f"Discriminator parameters: {count_parameters(discriminator)}")
        
        trainer = BasicGANTrainer(generator, discriminator, device=self.device)
        
        optimizer_g = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
        optimizer_d = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
        
        loss_fn = nn.BCELoss()
        
        metrics_tracker = MetricsTracker("Basic GAN")
        self.metrics_trackers["Basic GAN"] = metrics_tracker
        
        first_images_saved = False
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            
            # Train
            g_loss, d_loss = trainer.train_epoch(
                train_loader, optimizer_g, optimizer_d,
                loss_fn, epoch=epoch
            )
            
            metrics_tracker.add_generator_loss(g_loss)
            metrics_tracker.add_discriminator_loss(d_loss)
            
            # Evaluate
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Evaluating...")
                with torch.no_grad():
                    generator.eval()
                    
                    for batch_idx in range(5):
                        z = torch.randn(config.BATCH_SIZE, 100).to(self.device)
                        fake_images = generator(z)
                        
                        if not first_images_saved:
                            metrics_tracker.set_first_iter_images(fake_images.cpu())
                            first_images_saved = True
                        
                        metrics_tracker.set_last_iter_images(fake_images.cpu())
                        
                        # Calculate diversity
                        diversity = calculate_diversity_score(fake_images)
                        metrics_tracker.add_eval_metrics({'diversity': diversity})
            
            # Save checkpoint
            if (epoch + 1) % config.CHECKPOINT_INTERVAL == 0:
                trainer.save_checkpoint(
                    {'generator': generator, 'discriminator': discriminator},
                    {'optimizer_g': optimizer_g, 'optimizer_d': optimizer_d},
                    epoch,
                    os.path.join(config.CHECKPOINT_DIR, "basic_gan", f"epoch_{epoch+1}.pth")
                )
        
        # Save final checkpoint
        trainer.save_checkpoint(
            {'generator': generator, 'discriminator': discriminator},
            {'optimizer_g': optimizer_g, 'optimizer_d': optimizer_d},
            num_epochs - 1,
            config.GAN_CONFIGS['basic_gan']['checkpoint_path']
        )
        
        return metrics_tracker
    
    def compare_models(self):
        """Compare all trained models"""
        print("\n" + "="*100)
        print("COMPARING ALL MODELS")
        print("="*100)
        
        all_metrics = []
        for model_name, tracker in self.metrics_trackers.items():
            metrics = tracker.get_summary()
            all_metrics.append(metrics)
            
            print(f"\n{model_name} Results:")
            print("-" * 50)
            for key, value in metrics.items():
                if key != 'model':
                    print(f"  {key}: {value:.6f}")
        
        # Save comparison results
        output_path = os.path.join(config.OUTPUT_DIR, "comparison_results.json")
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(all_metrics, f, indent=4)
        
        print(f"\nResults saved to {output_path}")
        
        # Generate comparison plots
        plot_metrics_comparison(all_metrics, 
                              save_path=os.path.join(config.OUTPUT_DIR, "metrics_comparison.png"))
        
        # Plot loss curves for each model
        for model_name, tracker in self.metrics_trackers.items():
            plot_loss_curves(
                tracker.g_losses, tracker.d_losses,
                save_path=os.path.join(config.OUTPUT_DIR, f"{model_name}_loss_curves.png"),
                title=f"{model_name} - Generator vs Discriminator Loss"
            )
            
            # Save first and last iteration images
            if tracker.first_iter_images is not None:
                save_sample_images(
                    tracker.first_iter_images,
                    os.path.join(config.OUTPUT_DIR, f"{model_name}_first_iteration.png"),
                    f"{model_name} - First Iteration"
                )
            
            if tracker.last_iter_images is not None:
                save_sample_images(
                    tracker.last_iter_images,
                    os.path.join(config.OUTPUT_DIR, f"{model_name}_last_iteration.png"),
                    f"{model_name} - Last Iteration"
                )
        
        return all_metrics
    
    def run(self, num_epochs=10):
        """Run full comparison pipeline"""
        print("\n" + "="*100)
        print("GAN COMPARISON - STARTING TRAINING")
        print("="*100)
        
        dataset_name = getattr(config, "DATASET_NAME", "div2k")

        # Load data
        print("\nLoading training data...")
        sr_train_loader, sr_test_loader = create_sr_dataloaders(
            dataset_name=dataset_name,
            batch_size=config.BATCH_SIZE,
            lr_size=config.LR_SIZE,
            hr_size=config.HR_SIZE,
            train_split=config.TRAIN_TEST_SPLIT,
            num_workers=config.NUM_WORKERS,
            max_images=getattr(config, "MAX_IMAGES", 0) or None
        )

        gen_train_loader, gen_test_loader = create_generation_dataloaders(
            dataset_name=dataset_name,
            batch_size=config.BATCH_SIZE,
            img_size=config.HR_SIZE,
            train_split=config.TRAIN_TEST_SPLIT,
            num_workers=config.NUM_WORKERS,
            max_images=getattr(config, "MAX_IMAGES", 0) or None
        )
        
        # Train each model
        if config.TRAIN_SRGAN:
            self.train_srgan(sr_train_loader, sr_test_loader, num_epochs)
        
        if config.TRAIN_WGAN:
            self.train_wgan(gen_train_loader, gen_test_loader, num_epochs)
        
        if config.TRAIN_DCGAN:
            self.train_dcgan(gen_train_loader, gen_test_loader, num_epochs)
        
        if config.TRAIN_BASIC_GAN:
            self.train_basic_gan(gen_train_loader, gen_test_loader, num_epochs)
        
        # Compare and generate results
        comparison_results = self.compare_models()
        
        print("\n" + "="*100)
        print("TRAINING AND COMPARISON COMPLETE!")
        print("="*100)
        
        return comparison_results


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description='GAN Comparison for Super-Resolution')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs to train')
    parser.add_argument('--device', type=str, default='cpu', help='Device to use (cuda or cpu)')
    
    args = parser.parse_args()
    
    comparison = GANComparison(device=args.device)
    comparison.run(num_epochs=args.epochs)


if __name__ == "__main__":
    main()
