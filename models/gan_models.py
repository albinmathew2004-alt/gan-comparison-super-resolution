"""Models for GAN comparison project"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class ResidualBlock(nn.Module):
    """Residual block for SRGAN"""
    def __init__(self, channels=64):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        
    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return out + residual


class UpsampleBlock(nn.Module):
    """Upsampling block for SRGAN"""
    def __init__(self, channels, upscale_factor):
        super(UpsampleBlock, self).__init__()
        self.conv = nn.Conv2d(channels, channels * (upscale_factor ** 2), 
                              kernel_size=3, padding=1)
        self.pixel_shuffle = nn.PixelShuffle(upscale_factor)
        
    def forward(self, x):
        x = self.conv(x)
        x = self.pixel_shuffle(x)
        return x


# ===================== SRGAN Models =====================

class SRGANGenerator(nn.Module):
    """SRGAN Generator for super-resolution"""
    def __init__(self, num_residual_blocks=16, upscale_factor=4):
        super(SRGANGenerator, self).__init__()
        
        self.initial_conv = nn.Conv2d(3, 64, kernel_size=9, padding=4)
        
        # Residual blocks
        self.residual_blocks = nn.Sequential(
            *[ResidualBlock(64) for _ in range(num_residual_blocks)]
        )
        
        self.conv_after_residual = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn_after_residual = nn.BatchNorm2d(64)
        
        # Upsampling blocks
        self.upsample_blocks = nn.Sequential(
            *[UpsampleBlock(64, 2) for _ in range(int(np.log2(upscale_factor)))]
        )
        
        self.final_conv = nn.Conv2d(64, 3, kernel_size=9, padding=4)
        
    def forward(self, x):
        x = F.relu(self.initial_conv(x))
        residual = x
        x = self.residual_blocks(x)
        x = self.bn_after_residual(self.conv_after_residual(x))
        x = x + residual
        x = self.upsample_blocks(x)
        x = self.final_conv(x)
        x = torch.tanh(x)
        return x


class SRGANDiscriminator(nn.Module):
    """SRGAN Discriminator"""
    def __init__(self):
        super(SRGANDiscriminator, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, stride=2),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, stride=2),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, stride=2),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.pool = nn.AdaptiveAvgPool2d((8, 8))
        
        self.classifier = nn.Sequential(
            nn.Linear(256 * 8 * 8, 1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(1024, 1),
        )
        
    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


# ===================== WGAN Models =====================

class WGANGenerator(nn.Module):
    """WGAN Generator"""
    def __init__(self, latent_dim=100, channels_out=3):
        super(WGANGenerator, self).__init__()
        self.latent_dim = latent_dim
        
        self.fc = nn.Linear(latent_dim, 512 * 8 * 8)
        self.bn1 = nn.BatchNorm2d(512)
        
        self.conv1 = nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(256)
        
        self.conv2 = nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        self.conv3 = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)
        self.bn4 = nn.BatchNorm2d(64)
        
        self.conv4 = nn.ConvTranspose2d(64, channels_out, kernel_size=4, stride=2, padding=1)
        
    def forward(self, z):
        x = self.fc(z)
        x = x.view(-1, 512, 8, 8)
        x = F.relu(self.bn1(x))
        
        x = F.relu(self.bn2(self.conv1(x)))
        x = F.relu(self.bn3(self.conv2(x)))
        x = F.relu(self.bn4(self.conv3(x)))
        x = torch.tanh(self.conv4(x))
        return x


class WGANDiscriminator(nn.Module):
    """WGAN Discriminator (Critic)"""
    def __init__(self, channels_in=3):
        super(WGANDiscriminator, self).__init__()
        
        self.conv1 = nn.Conv2d(channels_in, 64, kernel_size=4, stride=2, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.conv4 = nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1)
        self.bn4 = nn.BatchNorm2d(512)

        self.pool = nn.AdaptiveAvgPool2d((8, 8))
        
        self.fc = nn.Linear(512 * 8 * 8, 1)
        
    def forward(self, x):
        x = F.leaky_relu(self.conv1(x), 0.2)
        x = F.leaky_relu(self.bn2(self.conv2(x)), 0.2)
        x = F.leaky_relu(self.bn3(self.conv3(x)), 0.2)
        x = F.leaky_relu(self.bn4(self.conv4(x)), 0.2)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


# ===================== DCGAN Models =====================

class DCGANGenerator(nn.Module):
    """DCGAN Generator"""
    def __init__(self, latent_dim=100, ngf=64, channels_out=3):
        super(DCGANGenerator, self).__init__()
        self.ngf = ngf
        
        self.fc = nn.Linear(latent_dim, ngf * 8 * 8 * 8)
        
        self.main = nn.Sequential(
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(ngf, channels_out, 4, 2, 1, bias=False),
            nn.Tanh()
        )
        
    def forward(self, z):
        # Handle both 2D (batch, latent) and 4D (batch, latent, 1, 1) inputs
        if z.dim() == 4:
            z = z.view(z.size(0), -1)
        x = self.fc(z)
        x = x.view(-1, self.ngf * 8, 8, 8)
        x = self.main(x)
        return x


class DCGANDiscriminator(nn.Module):
    """DCGAN Discriminator"""
    def __init__(self, ndf=64, channels_in=3):
        super(DCGANDiscriminator, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(channels_in, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.classifier = nn.Conv2d(ndf * 8, 1, kernel_size=1, stride=1, padding=0, bias=False)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        x = self.pool(x)
        x = torch.sigmoid(x)
        return x


# ===================== Basic GAN Models =====================

class BasicGANGenerator(nn.Module):
    """Basic GAN Generator"""
    def __init__(self, latent_dim=100, img_size=256):
        super(BasicGANGenerator, self).__init__()
        self.img_size = img_size
        
        self.fc1 = nn.Linear(latent_dim, 256)
        self.fc2 = nn.Linear(256, 512)
        self.fc3 = nn.Linear(512, 1024)
        self.fc4 = nn.Linear(1024, img_size * img_size * 3)
        
    def forward(self, z):
        x = F.relu(self.fc1(z))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = torch.tanh(self.fc4(x))
        x = x.view(-1, 3, self.img_size, self.img_size)
        return x


class BasicGANDiscriminator(nn.Module):
    """Basic GAN Discriminator"""
    def __init__(self, img_size=256):
        super(BasicGANDiscriminator, self).__init__()
        
        self.fc1 = nn.Linear(img_size * img_size * 3, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, 256)
        self.fc4 = nn.Linear(256, 1)
        
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = torch.sigmoid(self.fc4(x))
        return x
