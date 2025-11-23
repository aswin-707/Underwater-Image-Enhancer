"""
Quick Start Script
Generates sample data and trains a basic model for demonstration
"""

import os
import subprocess
import sys

def main():
    print("=" * 60)
    print("Underwater Image Enhancement System - Quick Start")
    print("=" * 60)
    
    # Step 1: Generate sample dataset
    print("\n[Step 1/3] Generating sample dataset...")
    try:
        from demo import create_sample_dataset
        create_sample_dataset(num_samples=100, output_dir='sample_data')
        print("✓ Sample dataset created successfully!")
    except Exception as e:
        print(f"✗ Error creating dataset: {e}")
        return
    
    # Step 2: Train model (short training for demo)
    print("\n[Step 2/3] Training model (this may take a while)...")
    print("Note: For a full training, use: python train.py --epochs 50")
    
    train_cmd = [
        sys.executable, 'train.py',
        '--epochs', '5',  # Short training for quick start
        '--batch-size', '8',
        '--num-samples', '100',
        '--image-size', '256'
    ]
    
    try:
        subprocess.run(train_cmd, check=True)
        print("✓ Model training completed!")
    except subprocess.CalledProcessError as e:
        print(f"✗ Training error: {e}")
        print("You can train manually later using: python train.py")
    except KeyboardInterrupt:
        print("\nTraining interrupted. You can resume later.")
    
    # Step 3: Test inference
    print("\n[Step 3/3] Testing inference...")
    if os.path.exists('checkpoints/best_model.pth'):
        print("✓ Model checkpoint found!")
        print("\nYou can now enhance images using:")
        print("  python inference.py --checkpoint checkpoints/best_model.pth --input <image_path>")
    else:
        print("⚠ No model checkpoint found. Please train the model first.")
        print("  Run: python train.py --epochs 50")
    
    print("\n" + "=" * 60)
    print("Quick start completed!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Train full model: python train.py --epochs 50")
    print("2. Enhance images: python inference.py --checkpoint checkpoints/best_model.pth --input <path>")
    print("3. View demo: python demo.py --checkpoint checkpoints/best_model.pth")

if __name__ == '__main__':
    main()

