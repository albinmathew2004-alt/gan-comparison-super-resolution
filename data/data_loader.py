"""Data loaders for DIV2K and Flickr2K datasets"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import kagglehub
from pathlib import Path
import random

import config


class SRDataset(Dataset):
    """Dataset for super-resolution training"""
    def __init__(self, image_paths, lr_size=64, hr_size=256, transform=None):
        self.image_paths = image_paths
        self.lr_size = lr_size
        self.hr_size = hr_size
        
        self.transform = transform or transforms.Compose([
            transforms.Resize((hr_size, hr_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        self.lr_transform = transforms.Compose([
            transforms.Resize((lr_size, lr_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        try:
            img = Image.open(self.image_paths[idx]).convert('RGB')
            hr = self.transform(img)
            lr = self.lr_transform(img)
            return {'lr': lr, 'hr': hr, 'path': self.image_paths[idx]}
        except Exception as e:
            print(f"Error loading image {self.image_paths[idx]}: {e}")
            # Return a dummy sample on error
            return {'lr': torch.randn(3, self.lr_size, self.lr_size),
                    'hr': torch.randn(3, self.hr_size, self.hr_size),
                    'path': self.image_paths[idx]}


class GenerationDataset(Dataset):
    """Dataset for general image generation (WGAN, DCGAN, Basic GAN)"""
    def __init__(self, image_paths, img_size=256, transform=None):
        self.image_paths = image_paths
        self.img_size = img_size
        
        self.transform = transform or transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        try:
            img = Image.open(self.image_paths[idx]).convert('RGB')
            img = self.transform(img)
            return img
        except Exception as e:
            print(f"Error loading image {self.image_paths[idx]}: {e}")
            return torch.randn(3, self.img_size, self.img_size)


class RandomSRDataset(Dataset):
    """Random tensors for fast pipeline smoke tests (no downloads)."""
    def __init__(self, length=64, lr_size=32, hr_size=128):
        self.length = length
        self.lr_size = lr_size
        self.hr_size = hr_size

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        lr = torch.randn(3, self.lr_size, self.lr_size)
        hr = torch.randn(3, self.hr_size, self.hr_size)
        return {'lr': lr, 'hr': hr, 'path': f'random_{idx}'}


class RandomImageDataset(Dataset):
    """Random images for unconditional GAN smoke tests (no downloads)."""
    def __init__(self, length=64, img_size=128):
        self.length = length
        self.img_size = img_size

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        return torch.randn(3, self.img_size, self.img_size)


def download_div2k_dataset(dataset_dir="./datasets"):
    """Download DIV2K dataset using kagglehub"""
    print("Downloading DIV2K dataset...")
    os.makedirs(dataset_dir, exist_ok=True)
    path = kagglehub.dataset_download("sharansmenon/div2k")
    return path


def download_flickr2k_dataset(dataset_dir="./datasets"):
    """Download Flickr2K dataset using kagglehub"""
    print("Downloading Flickr2K dataset...")
    os.makedirs(dataset_dir, exist_ok=True)
    path = kagglehub.dataset_download("daehoyang/flickr2k")
    return path


def get_image_paths(directory, extensions=('.jpg', '.jpeg', '.png')):
    """Get all image paths from a directory"""
    image_paths = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.lower().endswith(extensions):
                image_paths.append(os.path.join(root, file))
    return sorted(image_paths)


def create_sr_dataloaders(dataset_name="div2k", batch_size=16, lr_size=64, hr_size=256,
                         train_split=0.8, num_workers=4, max_images=None):
    """Create data loaders for super-resolution training"""

    if getattr(config, "DUMMY_DATASET", False):
        train_len = 32
        test_len = 8
        train_dataset = RandomSRDataset(length=train_len, lr_size=lr_size, hr_size=hr_size)
        test_dataset = RandomSRDataset(length=test_len, lr_size=lr_size, hr_size=hr_size)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                                 num_workers=0, pin_memory=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                                num_workers=0, pin_memory=False)
        return train_loader, test_loader
    
    # Support combining both datasets for better training
    if dataset_name == "div2k":
        dataset_path = download_div2k_dataset()
        image_paths = get_image_paths(dataset_path)
    elif dataset_name == "flickr2k":
        dataset_path = download_flickr2k_dataset()
        image_paths = get_image_paths(dataset_path)
    elif dataset_name == "both" or dataset_name == "combined":
        # Use both datasets for more robust training
        print("Loading both DIV2K and Flickr2K datasets for comprehensive training...")
        div2k_path = download_div2k_dataset()
        flickr2k_path = download_flickr2k_dataset()
        image_paths = get_image_paths(div2k_path) + get_image_paths(flickr2k_path)
        print(f"Combined dataset: {len(image_paths)} total images")
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. Use 'div2k', 'flickr2k', or 'both'")
    
    # Get image paths (already done above for each case)

    if max_images is not None and max_images > 0:
        image_paths = image_paths[:max_images]
    
    if not image_paths:
        raise ValueError(f"No images found in {dataset_path}")
    
    # Split into train and test
    random.shuffle(image_paths)
    split_idx = int(len(image_paths) * train_split)
    train_paths = image_paths[:split_idx]
    test_paths = image_paths[split_idx:]
    
    # Create datasets
    train_dataset = SRDataset(train_paths, lr_size=lr_size, hr_size=hr_size)
    test_dataset = SRDataset(test_paths, lr_size=lr_size, hr_size=hr_size)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                             num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, 
                            num_workers=num_workers, pin_memory=True)
    
    return train_loader, test_loader


def create_generation_dataloaders(dataset_name="div2k", batch_size=16, img_size=256,
                                 train_split=0.8, num_workers=4, max_images=None):
    """Create data loaders for general image generation"""

    if getattr(config, "DUMMY_DATASET", False):
        train_len = 32
        test_len = 8
        train_dataset = RandomImageDataset(length=train_len, img_size=img_size)
        test_dataset = RandomImageDataset(length=test_len, img_size=img_size)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                                 num_workers=0, pin_memory=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                                num_workers=0, pin_memory=False)
        return train_loader, test_loader
    
    # Support combining both datasets for better training
    if dataset_name == "div2k":
        dataset_path = download_div2k_dataset()
        image_paths = get_image_paths(dataset_path)
    elif dataset_name == "flickr2k":
        dataset_path = download_flickr2k_dataset()
        image_paths = get_image_paths(dataset_path)
    elif dataset_name == "both" or dataset_name == "combined":
        # Use both datasets for more robust training
        print("Loading both DIV2K and Flickr2K datasets for comprehensive training...")
        div2k_path = download_div2k_dataset()
        flickr2k_path = download_flickr2k_dataset()
        image_paths = get_image_paths(div2k_path) + get_image_paths(flickr2k_path)
        print(f"Combined dataset: {len(image_paths)} total images")
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. Use 'div2k', 'flickr2k', or 'both'")
    
    # Get image paths (already done above for each case)

    if max_images is not None and max_images > 0:
        image_paths = image_paths[:max_images]
    
    if not image_paths:
        raise ValueError(f"No images found in {dataset_path}")
    
    # Split into train and test
    random.shuffle(image_paths)
    split_idx = int(len(image_paths) * train_split)
    train_paths = image_paths[:split_idx]
    test_paths = image_paths[split_idx:]
    
    # Create datasets
    train_dataset = GenerationDataset(train_paths, img_size=img_size)
    test_dataset = GenerationDataset(test_paths, img_size=img_size)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                             num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, 
                            num_workers=num_workers, pin_memory=True)
    
    return train_loader, test_loader
