"""
Training Script for Underwater Image Enhancement Model
"""

import os
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import argparse
from tqdm import tqdm
import numpy as np
from PIL import Image

from models.enhancement_model import UnderwaterEnhancementModel
from utils.dataset_utils import create_data_loaders
from utils.losses import CombinedLoss
from utils.metrics import calculate_metrics


def save_checkpoint(model, optimizer, epoch, loss, filepath):
    """Save model checkpoint"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, filepath)


def load_checkpoint(filepath, model, optimizer=None):
    """Load model checkpoint"""
    checkpoint = torch.load(filepath)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch'], checkpoint['loss']


def train_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    loss_components = {'l1': 0, 'l2': 0, 'perceptual': 0, 'ssim': 0}
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    for batch_idx, (degraded, clear) in enumerate(pbar):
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
        
        # Update statistics
        total_loss += loss.item()
        for key in loss_components:
            loss_components[key] += loss_dict[key]
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'l1': f'{loss_dict["l1"]:.4f}',
            'l2': f'{loss_dict["l2"]:.4f}'
        })
    
    avg_loss = total_loss / len(train_loader)
    for key in loss_components:
        loss_components[key] /= len(train_loader)
    
    return avg_loss, loss_components


def validate(model, val_loader, criterion, device):
    """Validate the model"""
    model.eval()
    total_loss = 0
    total_psnr = 0
    total_ssim = 0
    loss_components = {'l1': 0, 'l2': 0, 'perceptual': 0, 'ssim': 0}
    
    with torch.no_grad():
        for degraded, clear in tqdm(val_loader, desc='Validating'):
            degraded = degraded.to(device)
            clear = clear.to(device)
            
            # Forward pass
            enhanced = model(degraded)
            
            # Calculate loss
            loss, loss_dict = criterion(enhanced, clear)
            
            # Calculate metrics
            metrics = calculate_metrics(enhanced, clear)
            
            # Update statistics
            total_loss += loss.item()
            total_psnr += metrics['psnr']
            total_ssim += metrics['ssim']
            for key in loss_components:
                loss_components[key] += loss_dict[key]
    
    avg_loss = total_loss / len(val_loader)
    avg_psnr = total_psnr / len(val_loader)
    avg_ssim = total_ssim / len(val_loader)
    for key in loss_components:
        loss_components[key] /= len(val_loader)
    
    return avg_loss, avg_psnr, avg_ssim, loss_components


def main():
    parser = argparse.ArgumentParser(description='Train Underwater Image Enhancement Model')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--num-samples', type=int, default=1000, help='Number of synthetic samples')
    parser.add_argument('--image-size', type=int, default=256, help='Image size')
    parser.add_argument('--synthetic', action='store_true', default=True, help='Use synthetic dataset')
    parser.add_argument('--degraded-dir', type=str, default=None, help='Directory with degraded images')
    parser.add_argument('--clear-dir', type=str, default=None, help='Directory with clear images')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints', help='Checkpoint directory')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='Device')
    
    args = parser.parse_args()
    
    # Create directories
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    
    # Setup device
    device = torch.device(args.device)
    print(f'Using device: {device}')
    
    # Create data loaders
    print('Creating data loaders...')
    train_loader, val_loader = create_data_loaders(
        synthetic=args.synthetic,
        batch_size=args.batch_size,
        num_samples=args.num_samples,
        degraded_dir=args.degraded_dir,
        clear_dir=args.clear_dir,
        image_size=(args.image_size, args.image_size)
    )
    
    # Create model
    print('Creating model...')
    model = UnderwaterEnhancementModel(in_channels=3, out_channels=3).to(device)
    
    # Loss function
    criterion = CombinedLoss(
        l1_weight=1.0,
        l2_weight=1.0,
        perceptual_weight=0.1,
        ssim_weight=0.1
    )
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # TensorBoard writer
    writer = SummaryWriter('logs')
    
    # Resume from checkpoint if specified
    start_epoch = 0
    if args.resume:
        print(f'Loading checkpoint from {args.resume}...')
        start_epoch, _ = load_checkpoint(args.resume, model, optimizer)
        start_epoch += 1
    
    # Training loop
    best_val_loss = float('inf')
    print('Starting training...')
    
    for epoch in range(start_epoch, args.epochs):
        # Train
        train_loss, train_loss_components = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        
        # Validate
        val_loss, val_psnr, val_ssim, val_loss_components = validate(
            model, val_loader, criterion, device
        )
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Log to TensorBoard
        writer.add_scalar('Loss/Train', train_loss, epoch)
        writer.add_scalar('Loss/Validation', val_loss, epoch)
        writer.add_scalar('Metrics/PSNR', val_psnr, epoch)
        writer.add_scalar('Metrics/SSIM', val_ssim, epoch)
        
        for key in train_loss_components:
            writer.add_scalar(f'Loss/Train_{key}', train_loss_components[key], epoch)
            writer.add_scalar(f'Loss/Val_{key}', val_loss_components[key], epoch)
        
        print(f'Epoch {epoch+1}/{args.epochs}:')
        print(f'  Train Loss: {train_loss:.4f}')
        print(f'  Val Loss: {val_loss:.4f}')
        print(f'  Val PSNR: {val_psnr:.2f} dB')
        print(f'  Val SSIM: {val_ssim:.4f}')
        
        # Save checkpoint
        checkpoint_path = os.path.join(args.checkpoint_dir, f'checkpoint_epoch_{epoch+1}.pth')
        save_checkpoint(model, optimizer, epoch, val_loss, checkpoint_path)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_path = os.path.join(args.checkpoint_dir, 'best_model.pth')
            save_checkpoint(model, optimizer, epoch, val_loss, best_model_path)
            print(f'  Saved best model (Val Loss: {val_loss:.4f})')
    
    print('Training completed!')
    writer.close()


if __name__ == '__main__':
    main()

