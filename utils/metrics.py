"""
Evaluation Metrics for Underwater Image Enhancement
"""

import torch
import numpy as np
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr


def calculate_psnr(img1, img2):
    """
    Calculate PSNR between two images
    """
    if isinstance(img1, torch.Tensor):
        img1 = img1.detach().cpu().numpy()
    if isinstance(img2, torch.Tensor):
        img2 = img2.detach().cpu().numpy()
    
    # Ensure images are in [0, 1] range
    img1 = np.clip(img1, 0, 1)
    img2 = np.clip(img2, 0, 1)
    
    # Convert to [0, 255] for PSNR calculation
    img1 = (img1 * 255).astype(np.uint8)
    img2 = (img2 * 255).astype(np.uint8)
    
    if img1.ndim == 4:  # Batch of images
        psnr_values = []
        for i in range(img1.shape[0]):
            psnr_val = psnr(img1[i], img2[i], data_range=255)
            psnr_values.append(psnr_val)
        return np.mean(psnr_values)
    else:
        return psnr(img1, img2, data_range=255)


def calculate_ssim(img1, img2):
    """
    Calculate SSIM between two images
    """
    if isinstance(img1, torch.Tensor):
        img1 = img1.detach().cpu().numpy()
    if isinstance(img2, torch.Tensor):
        img2 = img2.detach().cpu().numpy()
    
    # Ensure images are in [0, 1] range
    img1 = np.clip(img1, 0, 1)
    img2 = np.clip(img2, 0, 1)
    
    # Convert to [0, 255] for SSIM calculation
    img1 = (img1 * 255).astype(np.uint8)
    img2 = (img2 * 255).astype(np.uint8)
    
    if img1.ndim == 4:  # Batch of images
        ssim_values = []
        for i in range(img1.shape[0]):
            if img1[i].shape[0] == 3:  # RGB image
                ssim_val = ssim(img1[i].transpose(1, 2, 0), 
                              img2[i].transpose(1, 2, 0), 
                              multichannel=True, 
                              data_range=255)
            else:
                ssim_val = ssim(img1[i], img2[i], data_range=255)
            ssim_values.append(ssim_val)
        return np.mean(ssim_values)
    else:
        if img1.shape[0] == 3:  # RGB image
            return ssim(img1.transpose(1, 2, 0), 
                       img2.transpose(1, 2, 0), 
                       multichannel=True, 
                       data_range=255)
        else:
            return ssim(img1, img2, data_range=255)


def calculate_metrics(pred, target):
    """
    Calculate all metrics for a batch of images
    """
    psnr_val = calculate_psnr(pred, target)
    ssim_val = calculate_ssim(pred, target)
    
    return {
        'psnr': psnr_val,
        'ssim': ssim_val
    }

