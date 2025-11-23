"""
Loss Functions for Underwater Image Enhancement
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg16


class PerceptualLoss(nn.Module):
    """
    Perceptual loss using VGG features
    """
    def __init__(self):
        super(PerceptualLoss, self).__init__()
        vgg = vgg16(pretrained=True).features
        self.feature_extractor = nn.Sequential(*list(vgg.children())[:16]).eval()
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
    
    def forward(self, pred, target):
        pred_features = self.feature_extractor(pred)
        target_features = self.feature_extractor(target)
        return F.mse_loss(pred_features, target_features)


class CombinedLoss(nn.Module):
    """
    Combined loss function for underwater image enhancement
    Includes L1, L2, perceptual, and SSIM losses
    """
    def __init__(self, l1_weight=1.0, l2_weight=1.0, perceptual_weight=0.1, ssim_weight=0.1):
        super(CombinedLoss, self).__init__()
        self.l1_weight = l1_weight
        self.l2_weight = l2_weight
        self.perceptual_weight = perceptual_weight
        self.ssim_weight = ssim_weight
        
        self.l1_loss = nn.L1Loss()
        self.l2_loss = nn.MSELoss()
        self.perceptual_loss = PerceptualLoss()
    
    def ssim_loss(self, pred, target):
        """
        Simplified SSIM loss
        """
        mu1 = pred.mean(dim=[2, 3], keepdim=True)
        mu2 = target.mean(dim=[2, 3], keepdim=True)
        
        sigma1_sq = ((pred - mu1) ** 2).mean(dim=[2, 3], keepdim=True)
        sigma2_sq = ((target - mu2) ** 2).mean(dim=[2, 3], keepdim=True)
        sigma12 = ((pred - mu1) * (target - mu2)).mean(dim=[2, 3], keepdim=True)
        
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        
        ssim = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1 ** 2 + mu2 ** 2 + C1) * (sigma1_sq + sigma2_sq + C2))
        
        return 1 - ssim.mean()
    
    def forward(self, pred, target):
        l1 = self.l1_loss(pred, target)
        l2 = self.l2_loss(pred, target)
        perceptual = self.perceptual_loss(pred, target)
        ssim = self.ssim_loss(pred, target)
        
        total_loss = (self.l1_weight * l1 + 
                     self.l2_weight * l2 + 
                     self.perceptual_weight * perceptual + 
                     self.ssim_weight * ssim)
        
        return total_loss, {
            'l1': l1.item(),
            'l2': l2.item(),
            'perceptual': perceptual.item(),
            'ssim': ssim.item()
        }

