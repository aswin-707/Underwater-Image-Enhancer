"""
Demo Script for Underwater Image Enhancement
Creates sample images and demonstrates the enhancement
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2

from models.enhancement_model import UnderwaterEnhancementModel
from utils.dataset_utils import SyntheticUnderwaterDataset


def create_sample_dataset(num_samples=10, output_dir='sample_data'):
    """Create sample underwater images for demonstration"""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'degraded'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'clear'), exist_ok=True)
    
    dataset = SyntheticUnderwaterDataset(num_samples=num_samples, image_size=(256, 256))
    
    print(f'Generating {num_samples} sample images...')
    for i in range(num_samples):
        degraded, clear = dataset[i]
        
        # Convert to numpy
        degraded_img = degraded.permute(1, 2, 0).numpy()
        clear_img = clear.permute(1, 2, 0).numpy()
        
        # Clamp and convert to uint8
        degraded_img = (np.clip(degraded_img, 0, 1) * 255).astype(np.uint8)
        clear_img = (np.clip(clear_img, 0, 1) * 255).astype(np.uint8)
        
        # Save images
        degraded_path = os.path.join(output_dir, 'degraded', f'sample_{i:03d}.png')
        clear_path = os.path.join(output_dir, 'clear', f'sample_{i:03d}.png')
        
        Image.fromarray(degraded_img).save(degraded_path)
        Image.fromarray(clear_img).save(clear_path)
    
    print(f'Sample images saved to {output_dir}')


def visualize_enhancement(model, image_path, device, save_path=None):
    """Visualize enhancement results"""
    # Load and preprocess image
    img = Image.open(image_path).convert('RGB')
    img_array = np.array(img).astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).float().unsqueeze(0).to(device)
    
    # Enhance
    model.eval()
    with torch.no_grad():
        enhanced_tensor = model(img_tensor)
    
    # Postprocess
    enhanced_array = enhanced_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    enhanced_array = np.clip(enhanced_array, 0, 1)
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    axes[0].imshow(img_array)
    axes[0].set_title('Original Underwater Image', fontsize=14)
    axes[0].axis('off')
    
    axes[1].imshow(enhanced_array)
    axes[1].set_title('Enhanced Image', fontsize=14)
    axes[1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Visualization saved to {save_path}')
    else:
        plt.show()
    
    plt.close()


def demo_without_training():
    """Demo with untrained model (for testing)"""
    print("Creating sample dataset...")
    create_sample_dataset(num_samples=5, output_dir='sample_data')
    
    print("\nLoading model (untrained)...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UnderwaterEnhancementModel().to(device)
    model.eval()
    
    print("\nDemonstrating enhancement on sample images...")
    sample_dir = 'sample_data/degraded'
    if os.path.exists(sample_dir):
        sample_files = [f for f in os.listdir(sample_dir) if f.endswith('.png')]
        for sample_file in sample_files[:3]:  # Show first 3
            sample_path = os.path.join(sample_dir, sample_file)
            output_path = f'visualization_{sample_file}'
            visualize_enhancement(model, sample_path, device, output_path)
    
    print("\nNote: For best results, train the model first using train.py")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Demo Underwater Image Enhancement')
    parser.add_argument('--checkpoint', type=str, default=None, help='Path to trained model checkpoint')
    parser.add_argument('--create-samples', action='store_true', help='Create sample dataset')
    parser.add_argument('--num-samples', type=int, default=10, help='Number of samples to create')
    
    args = parser.parse_args()
    
    if args.create_samples:
        create_sample_dataset(num_samples=args.num_samples, output_dir='sample_data')
    elif args.checkpoint:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = UnderwaterEnhancementModel().to(device)
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        # Demo with trained model
        sample_dir = 'sample_data/degraded'
        if os.path.exists(sample_dir):
            sample_files = [f for f in os.listdir(sample_dir) if f.endswith('.png')]
            for sample_file in sample_files[:5]:
                sample_path = os.path.join(sample_dir, sample_file)
                output_path = f'visualization_{sample_file}'
                visualize_enhancement(model, sample_path, device, output_path)
    else:
        demo_without_training()

