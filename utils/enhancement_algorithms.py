"""
Traditional Image Enhancement Algorithms for Underwater Images
Includes CLAHE, White Balance, Color Correction, and Fusion-based methods
"""

import numpy as np
import cv2
from PIL import Image


def apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)
    
    Args:
        image: Input image (numpy array or PIL Image)
        clip_limit: Threshold for contrast limiting
        tile_grid_size: Size of grid for histogram equalization
    
    Returns:
        Enhanced image as numpy array
    """
    # Convert PIL to numpy if needed
    if isinstance(image, Image.Image):
        img_array = np.array(image)
    else:
        img_array = image.copy()
    
    # Ensure uint8
    if img_array.dtype != np.uint8:
        img_array = (np.clip(img_array, 0, 1) * 255).astype(np.uint8)
    
    # Convert RGB to LAB color space
    if len(img_array.shape) == 3 and img_array.shape[2] == 3:
        lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        l_enhanced = clahe.apply(l)
        
        # Merge channels and convert back to RGB
        lab_enhanced = cv2.merge([l_enhanced, a, b])
        enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)
    else:
        # Grayscale
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        enhanced = clahe.apply(img_array)
    
    return enhanced


def apply_white_balance(image, method='gray_world'):
    """
    Apply White Balance correction
    
    Args:
        image: Input image (numpy array or PIL Image)
        method: 'gray_world' or 'simple'
    
    Returns:
        White-balanced image as numpy array
    """
    # Convert PIL to numpy if needed
    if isinstance(image, Image.Image):
        img_array = np.array(image).astype(np.float32)
    else:
        img_array = image.astype(np.float32)
    
    # Normalize to 0-1 if needed
    if img_array.max() > 1.0:
        img_array = img_array / 255.0
    
    if len(img_array.shape) == 3 and img_array.shape[2] == 3:
        if method == 'gray_world':
            # Gray World Algorithm
            r, g, b = img_array[:, :, 0], img_array[:, :, 1], img_array[:, :, 2]
            
            # Calculate average values
            avg_r = np.mean(r)
            avg_g = np.mean(g)
            avg_b = np.mean(b)
            
            # Calculate gains
            avg_gray = (avg_r + avg_g + avg_b) / 3.0
            gain_r = avg_gray / (avg_r + 1e-5)
            gain_g = avg_gray / (avg_g + 1e-5)
            gain_b = avg_gray / (avg_b + 1e-5)
            
            # Apply gains
            r_balanced = np.clip(r * gain_r, 0, 1)
            g_balanced = np.clip(g * gain_g, 0, 1)
            b_balanced = np.clip(b * gain_b, 0, 1)
            
            balanced = np.stack([r_balanced, g_balanced, b_balanced], axis=2)
        
        elif method == 'simple':
            # Simple white balance - normalize each channel
            for i in range(3):
                channel = img_array[:, :, i]
                max_val = np.percentile(channel, 99.9)
                min_val = np.percentile(channel, 0.1)
                if max_val > min_val:
                    img_array[:, :, i] = np.clip((channel - min_val) / (max_val - min_val), 0, 1)
            balanced = img_array
        else:
            balanced = img_array
    else:
        balanced = img_array
    
    # Convert back to uint8
    balanced = (np.clip(balanced, 0, 1) * 255).astype(np.uint8)
    
    return balanced


def apply_color_correction(image, saturation_factor=1.2):
    """
    Apply color correction to underwater images
    
    Args:
        image: Input image (numpy array or PIL Image)
        saturation_factor: Factor to enhance color saturation
    
    Returns:
        Color-corrected image as numpy array
    """
    # Convert PIL to numpy if needed
    if isinstance(image, Image.Image):
        img_array = np.array(image).astype(np.float32)
    else:
        img_array = image.astype(np.float32)
    
    # Normalize to 0-1 if needed
    if img_array.max() > 1.0:
        img_array = img_array / 255.0
    
    if len(img_array.shape) == 3 and img_array.shape[2] == 3:
        # Convert to HSV
        hsv = cv2.cvtColor((img_array * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation_factor, 0, 255)  # Enhance saturation
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.1, 0, 255)  # Slight brightness boost
        
        # Convert back to RGB
        corrected = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    else:
        corrected = (img_array * 255).astype(np.uint8)
    
    return corrected


def apply_white_balance_and_color_correction(image):
    """
    Combined White Balance + Color Correction
    
    Args:
        image: Input image (numpy array or PIL Image)
    
    Returns:
        Enhanced image as numpy array
    """
    # First apply white balance
    balanced = apply_white_balance(image, method='gray_world')
    
    # Then apply color correction
    corrected = apply_color_correction(balanced, saturation_factor=1.3)
    
    return corrected


def apply_fusion_enhancement(image):
    """
    Fusion-based enhancement combining multiple techniques
    
    Args:
        image: Input image (numpy array or PIL Image)
    
    Returns:
        Fusion-enhanced image as numpy array
    """
    # Convert PIL to numpy if needed
    if isinstance(image, Image.Image):
        img_array = np.array(image).astype(np.float32)
    else:
        img_array = image.astype(np.float32)
    
    # Normalize to 0-1 if needed
    if img_array.max() > 1.0:
        img_array = img_array / 255.0
    
    # Method 1: CLAHE
    clahe_result = apply_clahe((img_array * 255).astype(np.uint8))
    clahe_result = clahe_result.astype(np.float32) / 255.0
    
    # Method 2: White Balance + Color Correction
    wbcc_result = apply_white_balance_and_color_correction((img_array * 255).astype(np.uint8))
    wbcc_result = wbcc_result.astype(np.float32) / 255.0
    
    # Method 3: Gamma correction
    gamma = 1.2
    gamma_result = np.power(img_array, 1.0 / gamma)
    
    # Fusion weights (can be adjusted)
    w1, w2, w3 = 0.4, 0.4, 0.2
    
    # Weighted fusion
    fused = w1 * clahe_result + w2 * wbcc_result + w3 * gamma_result
    
    # Post-processing: slight sharpening
    if len(fused.shape) == 3:
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]]) * 0.1
        fused = cv2.filter2D(fused, -1, kernel)
    
    # Clamp and convert to uint8
    fused = np.clip(fused, 0, 1)
    fused = (fused * 255).astype(np.uint8)
    
    return fused


def enhance_image(image, method='fusion'):
    """
    Main enhancement function
    
    Args:
        image: Input image (numpy array or PIL Image)
        method: 'clahe', 'white_balance', 'color_correction', 'white_balance_color', or 'fusion'
    
    Returns:
        Enhanced image as numpy array
    """
    if method == 'clahe':
        return apply_clahe(image)
    elif method == 'white_balance':
        return apply_white_balance(image)
    elif method == 'color_correction':
        return apply_color_correction(image)
    elif method == 'white_balance_color':
        return apply_white_balance_and_color_correction(image)
    elif method == 'fusion':
        return apply_fusion_enhancement(image)
    else:
        # Default: return original
        if isinstance(image, Image.Image):
            return np.array(image)
        return image

