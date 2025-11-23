"""
Example Usage Script
Demonstrates how to use the underwater image enhancement system programmatically
"""

import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from models.enhancement_model import UnderwaterEnhancementModel
from utils.dataset_utils import SyntheticUnderwaterDataset, create_data_loaders
from utils.losses import CombinedLoss
from utils.metrics import calculate_metrics


def example_1_create_dataset():
    """Example 1: Create synthetic underwater dataset"""
    print("Example 1: Creating synthetic dataset...")
    
    dataset = SyntheticUnderwaterDataset(num_samples=10, image_size=(256, 256))
    
    # Get a sample
    degraded, clear = dataset[0]
    
    # Visualize
    degraded_img = degraded.permute(1, 2, 0).numpy()
    clear_img = clear.permute(1, 2, 0).numpy()
    
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(np.clip(degraded_img, 0, 1))
    axes[0].set_title('Degraded Underwater Image')
    axes[0].axis('off')
    
    axes[1].imshow(np.clip(clear_img, 0, 1))
    axes[1].set_title('Clear Image (Target)')
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig('example_dataset_sample.png', dpi=150)
    print("Sample saved to example_dataset_sample.png")
    plt.close()


def example_2_load_model():
    """Example 2: Load and use the model"""
    print("\nExample 2: Loading model...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UnderwaterEnhancementModel().to(device)
    model.eval()
    
    print(f"Model loaded on {device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    return model, device


def example_3_enhance_image(model, device):
    """Example 3: Enhance a single image"""
    print("\nExample 3: Enhancing an image...")
    
    # Create a sample degraded image
    dataset = SyntheticUnderwaterDataset(num_samples=1, image_size=(256, 256))
    degraded, clear = dataset[0]
    
    # Add batch dimension and move to device
    degraded_batch = degraded.unsqueeze(0).to(device)
    
    # Enhance
    with torch.no_grad():
        enhanced = model(degraded_batch)
    
    # Convert to numpy for visualization
    degraded_img = degraded.permute(1, 2, 0).numpy()
    enhanced_img = enhanced.squeeze(0).permute(1, 2, 0).cpu().numpy()
    clear_img = clear.permute(1, 2, 0).numpy()
    
    # Visualize
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(np.clip(degraded_img, 0, 1))
    axes[0].set_title('Input (Degraded)')
    axes[0].axis('off')
    
    axes[1].imshow(np.clip(enhanced_img, 0, 1))
    axes[1].set_title('Enhanced')
    axes[1].axis('off')
    
    axes[2].imshow(np.clip(clear_img, 0, 1))
    axes[2].set_title('Ground Truth')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig('example_enhancement.png', dpi=150)
    print("Enhancement result saved to example_enhancement.png")
    plt.close()
    
    # Calculate metrics
    metrics = calculate_metrics(enhanced, clear.unsqueeze(0).to(device))
    print(f"PSNR: {metrics['psnr']:.2f} dB")
    print(f"SSIM: {metrics['ssim']:.4f}")


def example_4_training_loop():
    """Example 4: Training loop structure"""
    print("\nExample 4: Training loop structure...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create model
    model = UnderwaterEnhancementModel().to(device)
    
    # Create data loaders
    train_loader, val_loader = create_data_loaders(
        synthetic=True,
        batch_size=4,
        num_samples=20,
        image_size=(256, 256)
    )
    
    # Loss function
    criterion = CombinedLoss()
    
    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # Training for one epoch (example)
    model.train()
    print("Training for 1 epoch (example)...")
    
    for batch_idx, (degraded, clear) in enumerate(train_loader):
        degraded = degraded.to(device)
        clear = clear.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        enhanced = model(degraded)
        
        # Calculate loss
        loss, loss_dict = criterion(enhanced, clear)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        if batch_idx % 2 == 0:
            print(f"  Batch {batch_idx}, Loss: {loss.item():.4f}")
    
    print("Training example completed!")


def example_5_batch_processing():
    """Example 5: Process multiple images in batch"""
    print("\nExample 5: Batch processing...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UnderwaterEnhancementModel().to(device)
    model.eval()
    
    # Create batch of images
    dataset = SyntheticUnderwaterDataset(num_samples=4, image_size=(256, 256))
    batch_degraded = []
    batch_clear = []
    
    for i in range(4):
        degraded, clear = dataset[i]
        batch_degraded.append(degraded)
        batch_clear.append(clear)
    
    batch_degraded = torch.stack(batch_degraded).to(device)
    
    # Process batch
    with torch.no_grad():
        batch_enhanced = model(batch_degraded)
    
    print(f"Processed batch of {batch_degraded.shape[0]} images")
    print(f"Input shape: {batch_degraded.shape}")
    print(f"Output shape: {batch_enhanced.shape}")


def main():
    """Run all examples"""
    print("=" * 60)
    print("Underwater Image Enhancement - Example Usage")
    print("=" * 60)
    
    # Example 1: Create dataset
    example_1_create_dataset()
    
    # Example 2: Load model
    model, device = example_2_load_model()
    
    # Example 3: Enhance image
    example_3_enhance_image(model, device)
    
    # Example 4: Training loop
    example_4_training_loop()
    
    # Example 5: Batch processing
    example_5_batch_processing()
    
    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)


if __name__ == '__main__':
    main()

