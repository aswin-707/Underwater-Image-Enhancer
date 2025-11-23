"""
Dataset Utilities for Underwater Image Enhancement
Includes synthetic data generation and data loaders
"""

import os
import numpy as np
import cv2
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import random
from scipy import ndimage


class SyntheticUnderwaterDataset(Dataset):
    """
    Generates synthetic underwater images for training
    Simulates underwater conditions: color cast, haze, low contrast
    """
    def __init__(self, num_samples=1000, image_size=(256, 256), mode='train'):
        self.num_samples = num_samples
        self.image_size = image_size
        self.mode = mode
        
    def __len__(self):
        return self.num_samples
    
    def apply_underwater_effects(self, image):
        """
        Apply synthetic underwater effects to a clear image
        """
        # Convert to numpy array
        img = np.array(image).astype(np.float32) / 255.0
        
        # Random underwater color cast (blue-green tint)
        color_cast = np.random.uniform(0.6, 0.9)
        blue_green = np.random.uniform(0.7, 1.0)
        img[:, :, 0] *= color_cast  # Reduce red
        img[:, :, 1] *= blue_green  # Enhance green
        img[:, :, 2] *= blue_green  # Enhance blue
        
        # Add haze/fog effect
        haze_intensity = np.random.uniform(0.1, 0.4)
        haze = np.ones_like(img) * haze_intensity
        img = img * (1 - haze_intensity) + haze
        
        # Reduce contrast
        contrast = np.random.uniform(0.5, 0.8)
        img = img * contrast + (1 - contrast) * 0.5
        
        # Add noise
        noise_level = np.random.uniform(0.01, 0.05)
        noise = np.random.normal(0, noise_level, img.shape)
        img = img + noise
        
        # Blur effect (simulating light scattering)
        if np.random.random() > 0.5:
            blur_kernel = np.random.randint(3, 7)
            img = cv2.GaussianBlur(img, (blur_kernel, blur_kernel), 0)
        
        # Clamp values
        img = np.clip(img, 0, 1)
        
        return img
    
    def generate_synthetic_image(self):
        """
        Generate a synthetic clear image
        """
        h, w = self.image_size
        
        # Create base image with random patterns
        img = np.random.rand(h, w, 3).astype(np.float32)
        
        # Add geometric shapes (simulating objects)
        num_shapes = random.randint(2, 5)
        for _ in range(num_shapes):
            shape_type = random.choice(['circle', 'rectangle', 'ellipse'])
            color = np.random.rand(3)
            x = random.randint(0, w)
            y = random.randint(0, h)
            size = random.randint(20, 80)
            
            if shape_type == 'circle':
                cv2.circle(img, (x, y), size, color.tolist(), -1)
            elif shape_type == 'rectangle':
                cv2.rectangle(img, (x-size, y-size), (x+size, y+size), color.tolist(), -1)
            else:
                cv2.ellipse(img, (x, y), (size, size//2), 0, 0, 360, color.tolist(), -1)
        
        # Add texture
        texture = np.random.rand(h, w, 3) * 0.3
        img = img * 0.7 + texture
        
        # Normalize
        img = np.clip(img, 0, 1)
        
        return img
    
    def __getitem__(self, idx):
        # Generate synthetic clear image
        clear_image = self.generate_synthetic_image()
        
        # Apply underwater effects
        degraded_image = self.apply_underwater_effects(clear_image)
        
        # Convert to tensors
        degraded_tensor = torch.from_numpy(degraded_image).permute(2, 0, 1).float()
        clear_tensor = torch.from_numpy(clear_image).permute(2, 0, 1).float()
        
        return degraded_tensor, clear_tensor


class RealImageDataset(Dataset):
    """
    Dataset for real underwater images
    Expects pairs of degraded and clear images
    """
    def __init__(self, degraded_dir, clear_dir=None, image_size=(256, 256), transform=None):
        self.degraded_dir = degraded_dir
        self.clear_dir = clear_dir
        self.image_size = image_size
        self.transform = transform
        
        # Get list of images
        self.image_files = [f for f in os.listdir(degraded_dir) 
                           if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Load degraded image
        degraded_path = os.path.join(self.degraded_dir, self.image_files[idx])
        degraded = Image.open(degraded_path).convert('RGB')
        degraded = degraded.resize(self.image_size)
        
        # Load clear image if available, otherwise use degraded as target
        if self.clear_dir:
            clear_path = os.path.join(self.clear_dir, self.image_files[idx])
            if os.path.exists(clear_path):
                clear = Image.open(clear_path).convert('RGB')
                clear = clear.resize(self.image_size)
            else:
                clear = degraded
        else:
            clear = degraded
        
        # Convert to numpy and normalize
        degraded = np.array(degraded).astype(np.float32) / 255.0
        clear = np.array(clear).astype(np.float32) / 255.0
        
        # Apply transforms if provided
        if self.transform:
            degraded = self.transform(degraded)
            clear = self.transform(clear)
        
        # Convert to tensors
        degraded_tensor = torch.from_numpy(degraded).permute(2, 0, 1).float()
        clear_tensor = torch.from_numpy(clear).permute(2, 0, 1).float()
        
        return degraded_tensor, clear_tensor


def create_data_loaders(synthetic=True, batch_size=16, num_samples=1000, 
                       degraded_dir=None, clear_dir=None, image_size=(256, 256)):
    """
    Create data loaders for training and validation
    """
    if synthetic:
        # Use synthetic dataset
        train_dataset = SyntheticUnderwaterDataset(
            num_samples=num_samples, 
            image_size=image_size,
            mode='train'
        )
        val_dataset = SyntheticUnderwaterDataset(
            num_samples=num_samples // 10,
            image_size=image_size,
            mode='val'
        )
    else:
        # Use real image dataset
        if not degraded_dir:
            raise ValueError("degraded_dir must be provided for real image dataset")
        
        train_dataset = RealImageDataset(
            degraded_dir=degraded_dir,
            clear_dir=clear_dir,
            image_size=image_size
        )
        val_dataset = train_dataset  # For real data, use same dataset
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    return train_loader, val_loader

