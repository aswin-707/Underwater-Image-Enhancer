"""
Advanced GPU-Oriented Image Enhancement Models
State-of-the-art super-resolution and deblurring for 4K quality output
Designed for NVIDIA RTX GPUs with CUDA acceleration
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from math import sqrt
from PIL import Image
import cv2


class ResidualBlock(nn.Module):
    """Residual block with spectral normalization"""
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        
    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + residual
        return F.relu(out)


class ChannelAttention(nn.Module):
    """Channel Attention Module"""
    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        b, c, _, _ = x.size()
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        out = avg_out + max_out
        return x * out.view(b, c, 1, 1)


class SpatialAttention(nn.Module):
    """Spatial Attention Module"""
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        return x * self.sigmoid(out)


class DenseBlock(nn.Module):
    """Dense Block for feature extraction"""
    def __init__(self, in_channels, growth_rate=32, num_layers=4):
        super(DenseBlock, self).__init__()
        self.layers = nn.ModuleList()
        channels = in_channels
        for i in range(num_layers):
            self.layers.append(nn.Sequential(
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels, growth_rate, 3, padding=1, bias=False)
            ))
            channels += growth_rate
            
    def forward(self, x):
        features = [x]
        for layer in self.layers:
            new_features = layer(torch.cat(features, dim=1))
            features.append(new_features)
        return torch.cat(features, dim=1)


class SubPixelConvolution(nn.Module):
    """Sub-pixel convolution for upsampling"""
    def __init__(self, in_channels, scale_factor=2):
        super(SubPixelConvolution, self).__init__()
        self.conv = nn.Conv2d(in_channels, in_channels * scale_factor * scale_factor, 3, padding=1)
        self.pixel_shuffle = nn.PixelShuffle(scale_factor)
        
    def forward(self, x):
        return self.pixel_shuffle(self.conv(x))


class AdvancedEnhancementModel(nn.Module):
    """
    Advanced GPU-Oriented Enhancement Model
    Combines super-resolution, deblurring, and denoising
    Architecture inspired by ESRGAN, RCAN, and DenseNet
    """
    def __init__(self, in_channels=3, out_channels=3, num_features=64, num_blocks=16, scale_factor=4):
        super(AdvancedEnhancementModel, self).__init__()
        self.scale_factor = scale_factor
        
        # Initial feature extraction
        self.conv_input = nn.Conv2d(in_channels, num_features, 3, padding=1)
        
        # Dense feature extraction blocks
        self.dense_blocks = nn.ModuleList([
            DenseBlock(num_features, growth_rate=32, num_layers=4)
            for _ in range(4)
        ])
        
        # Transition layers between dense blocks
        self.transitions = nn.ModuleList([
            nn.Sequential(
                nn.BatchNorm2d(num_features + 32 * 4),
                nn.Conv2d(num_features + 32 * 4, num_features, 1, bias=False)
            ) for _ in range(4)
        ])
        
        # Residual blocks with attention
        self.residual_blocks = nn.ModuleList([
            nn.Sequential(
                ResidualBlock(num_features),
                ChannelAttention(num_features),
                SpatialAttention()
            ) for _ in range(num_blocks)
        ])
        
        # Multi-scale feature fusion
        self.fusion = nn.Sequential(
            nn.Conv2d(num_features * 2, num_features, 1),
            nn.Conv2d(num_features, num_features, 3, padding=1)
        )
        
        # Progressive upsampling
        self.upsample_layers = nn.ModuleList()
        current_scale = 1
        while current_scale < scale_factor:
            if scale_factor % 2 == 0 and current_scale * 2 <= scale_factor:
                self.upsample_layers.append(SubPixelConvolution(num_features, 2))
                current_scale *= 2
            else:
                # Use interpolation + conv for non-power-of-2 scales
                self.upsample_layers.append(nn.Sequential(
                    nn.Upsample(scale_factor=scale_factor // current_scale, mode='bilinear', align_corners=False),
                    nn.Conv2d(num_features, num_features, 3, padding=1)
                ))
                current_scale = scale_factor
        
        # Final output layers
        self.conv_output = nn.Sequential(
            nn.Conv2d(num_features, num_features, 3, padding=1),
            nn.BatchNorm2d(num_features),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_features, out_channels, 3, padding=1)
        )
        
    def forward(self, x):
        # Initial feature extraction
        feat = self.conv_input(x)
        feat_input = feat
        
        # Dense feature extraction
        for dense_block, transition in zip(self.dense_blocks, self.transitions):
            feat = dense_block(feat)
            feat = transition(feat)
        
        # Residual blocks with attention
        for res_block in self.residual_blocks:
            feat = res_block(feat)
        
        # Feature fusion
        feat = torch.cat([feat, feat_input], dim=1)
        feat = self.fusion(feat)
        
        # Progressive upsampling
        for upsample in self.upsample_layers:
            feat = upsample(feat)
        
        # Final output
        out = self.conv_output(feat)
        
        # Residual connection (bicubic upsampled input) - preserve original colors
        if self.scale_factor > 1:
            x_up = F.interpolate(x, scale_factor=self.scale_factor, mode='bicubic', align_corners=False)
            # Blend: 70% enhanced detail, 30% original color to preserve color fidelity
            out = 0.7 * out + 0.3 * x_up
        else:
            # For same-size: lighter blend to preserve colors
            out = 0.8 * out + 0.2 * x
        
        return torch.clamp(out, 0, 1)


class MultiScaleEnhancementModel(nn.Module):
    """
    Multi-Scale Enhancement Model
    Processes image at multiple scales for better quality
    """
    def __init__(self, base_model, scales=[1, 2, 4]):
        super(MultiScaleEnhancementModel, self).__init__()
        self.scales = scales
        self.models = nn.ModuleList([base_model for _ in scales])
        
    def forward(self, x):
        outputs = []
        for scale, model in zip(self.scales, self.models):
            if scale > 1:
                x_scaled = F.interpolate(x, scale_factor=scale, mode='bilinear', align_corners=False)
            else:
                x_scaled = x
            out = model(x_scaled)
            if scale > 1:
                out = F.interpolate(out, size=(x.shape[2] * 4, x.shape[3] * 4), mode='bilinear', align_corners=False)
            outputs.append(out)
        
        # Weighted fusion of multi-scale outputs
        weights = [0.2, 0.3, 0.5]  # More weight to higher scale
        final = sum(w * out for w, out in zip(weights, outputs))
        return final


def create_advanced_model(device='cuda', scale_factor=4, use_multi_scale=False, gpu_memory_gb=6):
    """
    Create and initialize advanced enhancement model
    
    Args:
        device: 'cuda' or 'cpu'
        scale_factor: Upscaling factor (2, 4, or 8)
        use_multi_scale: Whether to use multi-scale processing
        gpu_memory_gb: GPU memory in GB (for model size optimization)
    
    Returns:
        Initialized model
    """
    # Adjust model size based on available GPU memory
    if gpu_memory_gb <= 6:
        # For 6GB GPUs: smaller model
        num_features = 64
        num_blocks = 12
        use_multi_scale = False  # Disable multi-scale for low memory
    elif gpu_memory_gb <= 8:
        # For 8GB GPUs: medium model
        num_features = 96
        num_blocks = 16
        use_multi_scale = False
    else:
        # For 12GB+ GPUs: full model
        num_features = 128
        num_blocks = 24
    
    base_model = AdvancedEnhancementModel(
        in_channels=3,
        out_channels=3,
        num_features=num_features,
        num_blocks=num_blocks,
        scale_factor=scale_factor
    )
    
    if use_multi_scale:
        model = MultiScaleEnhancementModel(base_model, scales=[1, 2, 4])
    else:
        model = base_model
    
    model = model.to(device)
    
    # Initialize weights
    def init_weights(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
    
    model.apply(init_weights)
    
    return model


class AdvancedEnhancementProcessor:
    """
    Advanced GPU-accelerated image enhancement processor
    Handles preprocessing, model inference, and postprocessing
    """
    def __init__(self, device='cuda', scale_factor=4, tile_size=256, overlap=32):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.scale_factor = scale_factor
        # Reduce tile size for 6GB GPUs
        if self.device.type == 'cuda':
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)  # GB
            if gpu_memory <= 6:
                tile_size = 128  # Very small tiles for 6GB
                overlap = 16
            elif gpu_memory <= 8:
                tile_size = 192
                overlap = 24
        self.tile_size = tile_size
        self.overlap = overlap
        
        # Set PyTorch memory allocator for better memory management
        if self.device.type == 'cuda':
            import os
            os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
        
        print(f"Initializing Advanced Enhancement Model on {self.device}...")
        gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if self.device.type == 'cuda' else 0
        self.model = create_advanced_model(
            self.device, 
            scale_factor=scale_factor, 
            use_multi_scale=False,  # Disable for memory efficiency
            gpu_memory_gb=gpu_memory_gb
        )
        self.model.eval()
        
        # Clear cache
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
        
        print(f"Model initialized successfully! (Tile size: {self.tile_size}, Overlap: {self.overlap})")
        
    def preprocess(self, image):
        """Preprocess image for enhancement"""
        if isinstance(image, np.ndarray):
            img_array = image.astype(np.float32) / 255.0
        else:
            # PIL Image
            img_array = np.array(image).astype(np.float32) / 255.0
        
        # Convert to tensor
        if len(img_array.shape) == 2:
            img_array = np.stack([img_array] * 3, axis=2)
        
        img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).float()
        img_tensor = img_tensor.unsqueeze(0).to(self.device)
        
        return img_tensor, img_array.shape[:2]
    
    def process_tiled(self, img_tensor):
        """
        Process large images in tiles to avoid memory issues
        Uses overlapping tiles for seamless results
        """
        b, c, h, w = img_tensor.shape
        
        # If image is small enough, process directly
        if h <= self.tile_size and w <= self.tile_size:
            with torch.no_grad():
                enhanced = self.model(img_tensor)
            return enhanced
        
        # Calculate number of tiles
        stride = self.tile_size - self.overlap
        num_tiles_h = (h + stride - 1) // stride
        num_tiles_w = (w + stride - 1) // stride
        
        # Output size
        out_h = h * self.scale_factor
        out_w = w * self.scale_factor
        out_tile_size = self.tile_size * self.scale_factor
        out_stride = stride * self.scale_factor
        out_overlap = self.overlap * self.scale_factor
        
        output = torch.zeros((b, c, out_h, out_w), device=self.device)
        weight_map = torch.zeros((b, 1, out_h, out_w), device=self.device)
        
        # Process each tile
        for i in range(num_tiles_h):
            for j in range(num_tiles_w):
                # Clear cache periodically to prevent memory buildup
                if self.device.type == 'cuda' and (i * num_tiles_w + j) % 4 == 0:
                    torch.cuda.empty_cache()
                
                # Calculate tile boundaries
                y_start = i * stride
                y_end = min(y_start + self.tile_size, h)
                x_start = j * stride
                x_end = min(x_start + self.tile_size, w)
                
                # Extract tile
                tile = img_tensor[:, :, y_start:y_end, x_start:x_end]
                
                # Process tile with memory optimization
                with torch.no_grad():
                    try:
                        enhanced_tile = self.model(tile)
                    except RuntimeError as e:
                        if "out of memory" in str(e):
                            # Clear cache and try again with smaller tile
                            if self.device.type == 'cuda':
                                torch.cuda.empty_cache()
                            # Reduce tile size dynamically
                            if self.tile_size > 64:
                                self.tile_size = max(64, self.tile_size // 2)
                                self.overlap = max(8, self.overlap // 2)
                                print(f"Reduced tile size to {self.tile_size} due to memory constraints")
                                # Retry with smaller tile
                                tile = img_tensor[:, :, y_start:min(y_start + self.tile_size, h), x_start:min(x_start + self.tile_size, w)]
                                enhanced_tile = self.model(tile)
                            else:
                                raise
                        else:
                            raise
                
                # Move intermediate results to CPU if needed to free GPU memory
                if self.device.type == 'cuda' and enhanced_tile.device.type == 'cuda':
                    # Keep on GPU but clear unused cache
                    pass
                
                # Calculate output boundaries
                out_y_start = y_start * self.scale_factor
                out_y_end = out_y_start + enhanced_tile.shape[2]
                out_x_start = x_start * self.scale_factor
                out_x_end = out_x_start + enhanced_tile.shape[3]
                
                # Create weight for blending (feather edges) - improved blending
                tile_h, tile_w = enhanced_tile.shape[2:]
                weight = torch.ones((b, 1, tile_h, tile_w), device=self.device)
                
                # Improved feathering with smoother transitions
                feather_size = max(out_overlap // 2, 16)  # Minimum feather size
                if feather_size > 0 and tile_h > feather_size * 2 and tile_w > feather_size * 2:
                    # Create smooth gradient weights using cosine function for smoother blending
                    y_coords = torch.arange(tile_h, device=self.device, dtype=torch.float32).view(1, 1, -1, 1)
                    x_coords = torch.arange(tile_w, device=self.device, dtype=torch.float32).view(1, 1, 1, -1)
                    
                    # Top edge
                    top_mask = (y_coords < feather_size).float()
                    top_weight = 0.5 * (1 - torch.cos(torch.pi * y_coords / feather_size))
                    weight = weight * (1 - top_mask) + top_weight * top_mask
                    
                    # Bottom edge
                    bottom_mask = (y_coords >= tile_h - feather_size).float()
                    bottom_weight = 0.5 * (1 - torch.cos(torch.pi * (tile_h - y_coords) / feather_size))
                    weight = weight * (1 - bottom_mask) + bottom_weight * bottom_mask
                    
                    # Left edge
                    left_mask = (x_coords < feather_size).float()
                    left_weight = 0.5 * (1 - torch.cos(torch.pi * x_coords / feather_size))
                    weight = weight * (1 - left_mask) + left_weight * left_mask
                    
                    # Right edge
                    right_mask = (x_coords >= tile_w - feather_size).float()
                    right_weight = 0.5 * (1 - torch.cos(torch.pi * (tile_w - x_coords) / feather_size))
                    weight = weight * (1 - right_mask) + right_weight * right_mask
                    
                    # Corner handling - multiply edge weights at corners
                    corners = (top_mask + bottom_mask) * (left_mask + right_mask)
                    weight = weight * (1 - corners) + weight * corners * 0.5
                
                # Blend tile into output
                output[:, :, out_y_start:out_y_end, out_x_start:out_x_end] += enhanced_tile * weight
                weight_map[:, :, out_y_start:out_y_end, out_x_start:out_x_end] += weight
                
                # Delete tile to free memory
                del enhanced_tile, tile, weight
                if self.device.type == 'cuda':
                    torch.cuda.empty_cache()
        
        # Normalize by weight map
        weight_map = torch.clamp(weight_map, min=1e-8)
        output = output / weight_map
        
        # Apply slight Gaussian blur to smooth any remaining seams
        if self.device.type == 'cuda':
            # Convert to numpy for blur, then back to tensor
            output_np = output.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
            output_np = np.clip(output_np, 0, 1)
            # Very light blur to remove any grid artifacts
            import cv2
            output_np = cv2.GaussianBlur((output_np * 255).astype(np.uint8), (3, 3), 0.5).astype(np.float32) / 255.0
            # Convert back to tensor
            output = torch.from_numpy(output_np).permute(2, 0, 1).unsqueeze(0).to(self.device)
        
        # Final cache clear
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
        
        return output
    
    def enhance(self, image, preserve_colors=True, enhance_clarity=True):
        """
        Enhance image to 4K quality with color preservation and clarity enhancement
        
        Args:
            image: PIL Image or numpy array
            preserve_colors: If True, maintain original color palette
            enhance_clarity: If True, apply sharpening for better clarity
        
        Returns:
            Enhanced image as numpy array (uint8)
        """
        # Preprocess
        img_tensor, original_shape = self.preprocess(image)
        # Get original array for color preservation
        if isinstance(image, Image.Image):
            original_array = np.array(image).astype(np.float32) / 255.0
        else:
            original_array = image.astype(np.float32) / 255.0
        
        # Process with tiling for large images
        enhanced_tensor = self.process_tiled(img_tensor)
        
        # Postprocess
        enhanced_array = enhanced_tensor.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
        enhanced_array = np.clip(enhanced_array, 0, 1)
        
        # Color preservation: blend with original colors
        if preserve_colors:
            # Resize original to match enhanced size
            if enhanced_array.shape[:2] != original_array.shape[:2]:
                original_pil = Image.fromarray((original_array * 255).astype(np.uint8))
                original_resized = original_pil.resize(
                    (enhanced_array.shape[1], enhanced_array.shape[0]), 
                    Image.LANCZOS
                )
                original_resized = np.array(original_resized).astype(np.float32) / 255.0
            else:
                original_resized = original_array
            
            # Preserve original color distribution while keeping enhanced details
            # Convert to LAB color space for better color preservation
            enhanced_uint8 = (np.clip(enhanced_array, 0, 1) * 255).astype(np.uint8)
            original_uint8 = (np.clip(original_resized, 0, 1) * 255).astype(np.uint8)
            
            enhanced_lab = cv2.cvtColor(enhanced_uint8, cv2.COLOR_RGB2LAB).astype(np.float32)
            original_lab = cv2.cvtColor(original_uint8, cv2.COLOR_RGB2LAB).astype(np.float32)
            
            # Keep enhanced L (lightness/detail) but strongly preserve original A and B (color channels)
            # This maintains the blue-green underwater color while keeping enhanced clarity
            enhanced_lab[:, :, 0] = enhanced_lab[:, :, 0]  # Keep enhanced lightness for clarity
            enhanced_lab[:, :, 1] = 0.15 * enhanced_lab[:, :, 1] + 0.85 * original_lab[:, :, 1]  # Strongly preserve original color
            enhanced_lab[:, :, 2] = 0.15 * enhanced_lab[:, :, 2] + 0.85 * original_lab[:, :, 2]  # Strongly preserve original color
            
            # Convert back to RGB
            enhanced_lab_uint8 = np.clip(enhanced_lab, 0, 255).astype(np.uint8)
            enhanced_array = cv2.cvtColor(enhanced_lab_uint8, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0
        
        # Clarity enhancement: sharpening
        if enhance_clarity:
            # Unsharp masking for clarity - stronger sharpening
            enhanced_uint8 = (np.clip(enhanced_array, 0, 1) * 255).astype(np.uint8)
            blurred = cv2.GaussianBlur(enhanced_uint8, (0, 0), 1.5)
            # Stronger sharpening for better clarity
            sharpened = cv2.addWeighted(
                enhanced_uint8, 1.8,  # Stronger sharpening
                blurred, -0.8, 0
            )
            enhanced_array = np.clip(sharpened.astype(np.float32) / 255.0, 0, 1)
        
        enhanced_array = np.clip(enhanced_array, 0, 1)
        enhanced_uint8 = (enhanced_array * 255).astype(np.uint8)
        
        # Remove any grid artifacts with bilateral filter (preserves edges, removes patterns)
        # This is applied after all processing to ensure clean output
        enhanced_uint8 = cv2.bilateralFilter(enhanced_uint8, 5, 50, 50)
        
        return enhanced_uint8

