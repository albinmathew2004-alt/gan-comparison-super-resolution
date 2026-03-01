"""Training utilities and bases for GANs"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import os
from tqdm import tqdm
import numpy as np
from datetime import datetime


class GAN_Trainer:
    """Base trainer for GANs"""
    def __init__(self, device='cuda'):
        self.device = device
        self.g_losses = []
        self.d_losses = []
        
    def save_checkpoint(self, models, optimizers, epoch, save_path):
        """Save model checkpoint"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        checkpoint = {
            'epoch': epoch,
            'models': {k: v.state_dict() for k, v in models.items()},
            'optimizers': {k: v.state_dict() for k, v in optimizers.items()},
            'g_losses': self.g_losses,
            'd_losses': self.d_losses,
        }
        torch.save(checkpoint, save_path)
        print(f"Checkpoint saved to {save_path}")
    
    def load_checkpoint(self, models, optimizers, checkpoint_path):
        """Load model checkpoint"""
        if not os.path.exists(checkpoint_path):
            print(f"Checkpoint not found at {checkpoint_path}")
            return 0
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        for model_name, model in models.items():
            if model_name in checkpoint['models']:
                model.load_state_dict(checkpoint['models'][model_name])
        
        for opt_name, optimizer in optimizers.items():
            if opt_name in checkpoint['optimizers']:
                optimizer.load_state_dict(checkpoint['optimizers'][opt_name])
        
        self.g_losses = checkpoint.get('g_losses', [])
        self.d_losses = checkpoint.get('d_losses', [])
        
        print(f"Checkpoint loaded from {checkpoint_path}")
        return checkpoint.get('epoch', 0)


class SRGANTrainer(GAN_Trainer):
    """Trainer for SRGAN"""
    def __init__(self, generator, discriminator, device='cuda'):
        super().__init__(device)
        self.generator = generator.to(device)
        self.discriminator = discriminator.to(device)
        
    def train_epoch(self, train_loader, optimizer_g, optimizer_d, loss_fn_content, 
                   loss_fn_adversarial, content_weight=1.0, adversarial_weight=0.001, epoch=0):
        """Train for one epoch"""
        self.generator.train()
        self.discriminator.train()
        
        g_loss_epoch = 0
        d_loss_epoch = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        for batch_idx, batch in enumerate(pbar):
            lr = batch['lr'].to(self.device)
            hr = batch['hr'].to(self.device)
            batch_size = hr.size(0)
            
            # Train discriminator
            self.discriminator.zero_grad()
            
            # Real images
            real_output = self.discriminator(hr)
            real_labels = torch.ones(batch_size, 1).to(self.device)
            loss_d_real = loss_fn_adversarial(real_output, real_labels)
            
            # Fake images
            sr = self.generator(lr)
            fake_output = self.discriminator(sr.detach())
            fake_labels = torch.zeros(batch_size, 1).to(self.device)
            loss_d_fake = loss_fn_adversarial(fake_output, fake_labels)
            
            loss_d = loss_d_real + loss_d_fake
            loss_d.backward()
            optimizer_d.step()
            
            # Train generator
            self.generator.zero_grad()
            
            sr = self.generator(lr)
            fake_output = self.discriminator(sr)
            
            # Content loss
            loss_content = loss_fn_content(sr, hr)
            
            # Adversarial loss
            loss_adversarial = loss_fn_adversarial(fake_output, torch.ones_like(fake_output))
            
            loss_g = content_weight * loss_content + adversarial_weight * loss_adversarial
            loss_g.backward()
            optimizer_g.step()
            
            g_loss_epoch += loss_g.item()
            d_loss_epoch += loss_d.item()
            
            pbar.set_postfix({'G Loss': loss_g.item(), 'D Loss': loss_d.item()})
        
        g_loss_epoch /= len(train_loader)
        d_loss_epoch /= len(train_loader)
        
        self.g_losses.append(g_loss_epoch)
        self.d_losses.append(d_loss_epoch)
        
        return g_loss_epoch, d_loss_epoch


class WGANTrainer(GAN_Trainer):
    """Trainer for WGAN"""
    def __init__(self, generator, discriminator, device='cuda'):
        super().__init__(device)
        self.generator = generator.to(device)
        self.discriminator = discriminator.to(device)
    
    def train_epoch(self, train_loader, optimizer_g, optimizer_d, lambda_gp=10, 
                   critic_iterations=5, epoch=0):
        """Train for one epoch"""
        self.generator.train()
        self.discriminator.train()
        
        g_loss_epoch = 0
        d_loss_epoch = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        for batch_idx, batch in enumerate(pbar):
            real_images = batch.to(self.device)
            batch_size = real_images.size(0)
            
            # Train discriminator
            for _ in range(critic_iterations):
                self.discriminator.zero_grad()
                
                # Real images
                real_output = self.discriminator(real_images)
                
                # Fake images
                z = torch.randn(batch_size, 100).to(self.device)
                fake_images = self.generator(z)
                fake_output = self.discriminator(fake_images.detach())
                
                # WGAN loss
                loss_d = -torch.mean(real_output) + torch.mean(fake_output)
                
                loss_d.backward()
                optimizer_d.step()
                
                # Clip weights
                for param in self.discriminator.parameters():
                    param.data.clamp_(-0.01, 0.01)
            
            d_loss_epoch += loss_d.item()
            
            # Train generator
            self.generator.zero_grad()
            z = torch.randn(batch_size, 100).to(self.device)
            fake_images = self.generator(z)
            fake_output = self.discriminator(fake_images)
            
            loss_g = -torch.mean(fake_output)
            loss_g.backward()
            optimizer_g.step()
            
            g_loss_epoch += loss_g.item()
            
            pbar.set_postfix({'G Loss': loss_g.item(), 'D Loss': loss_d.item()})
        
        g_loss_epoch /= len(train_loader)
        d_loss_epoch /= len(train_loader)
        
        self.g_losses.append(g_loss_epoch)
        self.d_losses.append(d_loss_epoch)
        
        return g_loss_epoch, d_loss_epoch


class DCGANTrainer(GAN_Trainer):
    """Trainer for DCGAN"""
    def __init__(self, generator, discriminator, device='cuda'):
        super().__init__(device)
        self.generator = generator.to(device)
        self.discriminator = discriminator.to(device)
    
    def train_epoch(self, train_loader, optimizer_g, optimizer_d, loss_fn, 
                   label_smoothing=0.0, epoch=0):
        """Train for one epoch"""
        self.generator.train()
        self.discriminator.train()
        
        g_loss_epoch = 0
        d_loss_epoch = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        for batch_idx, batch in enumerate(pbar):
            real_images = batch.to(self.device)
            batch_size = real_images.size(0)
            
            # Train discriminator
            self.discriminator.zero_grad()
            
            # Real images
            real_output = self.discriminator(real_images)
            real_labels = torch.ones(batch_size, 1, 1, 1).to(self.device) * (1 - label_smoothing)
            loss_d_real = loss_fn(real_output, real_labels)
            
            # Fake images
            z = torch.randn(batch_size, 100, 1, 1).to(self.device)
            fake_images = self.generator(z)
            fake_output = self.discriminator(fake_images.detach())
            fake_labels = torch.zeros(batch_size, 1, 1, 1).to(self.device)
            loss_d_fake = loss_fn(fake_output, fake_labels)
            
            loss_d = loss_d_real + loss_d_fake
            loss_d.backward()
            optimizer_d.step()
            
            # Train generator
            self.generator.zero_grad()
            z = torch.randn(batch_size, 100, 1, 1).to(self.device)
            fake_images = self.generator(z)
            fake_output = self.discriminator(fake_images)
            real_labels = torch.ones(batch_size, 1, 1, 1).to(self.device)
            
            loss_g = loss_fn(fake_output, real_labels)
            loss_g.backward()
            optimizer_g.step()
            
            g_loss_epoch += loss_g.item()
            d_loss_epoch += loss_d.item()
            
            pbar.set_postfix({'G Loss': loss_g.item(), 'D Loss': loss_d.item()})
        
        g_loss_epoch /= len(train_loader)
        d_loss_epoch /= len(train_loader)
        
        self.g_losses.append(g_loss_epoch)
        self.d_losses.append(d_loss_epoch)
        
        return g_loss_epoch, d_loss_epoch


class BasicGANTrainer(GAN_Trainer):
    """Trainer for Basic GAN"""
    def __init__(self, generator, discriminator, device='cuda'):
        super().__init__(device)
        self.generator = generator.to(device)
        self.discriminator = discriminator.to(device)
    
    def train_epoch(self, train_loader, optimizer_g, optimizer_d, loss_fn, epoch=0):
        """Train for one epoch"""
        self.generator.train()
        self.discriminator.train()
        
        g_loss_epoch = 0
        d_loss_epoch = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        for batch_idx, batch in enumerate(pbar):
            real_images = batch.to(self.device)
            batch_size = real_images.size(0)
            
            # Train discriminator
            self.discriminator.zero_grad()
            
            # Real images
            real_output = self.discriminator(real_images)
            real_labels = torch.ones(batch_size, 1).to(self.device)
            loss_d_real = loss_fn(real_output, real_labels)
            
            # Fake images
            z = torch.randn(batch_size, 100).to(self.device)
            fake_images = self.generator(z)
            fake_output = self.discriminator(fake_images.detach())
            fake_labels = torch.zeros(batch_size, 1).to(self.device)
            loss_d_fake = loss_fn(fake_output, fake_labels)
            
            loss_d = loss_d_real + loss_d_fake
            loss_d.backward()
            optimizer_d.step()
            
            # Train generator
            self.generator.zero_grad()
            z = torch.randn(batch_size, 100).to(self.device)
            fake_images = self.generator(z)
            fake_output = self.discriminator(fake_images)
            real_labels = torch.ones(batch_size, 1).to(self.device)
            
            loss_g = loss_fn(fake_output, real_labels)
            loss_g.backward()
            optimizer_g.step()
            
            g_loss_epoch += loss_g.item()
            d_loss_epoch += loss_d.item()
            
            pbar.set_postfix({'G Loss': loss_g.item(), 'D Loss': loss_d.item()})
        
        g_loss_epoch /= len(train_loader)
        d_loss_epoch /= len(train_loader)
        
        self.g_losses.append(g_loss_epoch)
        self.d_losses.append(d_loss_epoch)
        
        return g_loss_epoch, d_loss_epoch
