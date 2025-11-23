"""
Test script to verify the setup is correct
"""

import sys

def test_imports():
    """Test if all modules can be imported"""
    print("Testing imports...")
    
    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
    except ImportError:
        print("✗ PyTorch not installed")
        return False
    
    try:
        from models.enhancement_model import UnderwaterEnhancementModel
        print("✓ Models imported successfully")
    except Exception as e:
        print(f"✗ Error importing models: {e}")
        return False
    
    try:
        from utils.dataset_utils import SyntheticUnderwaterDataset
        print("✓ Dataset utils imported successfully")
    except Exception as e:
        print(f"✗ Error importing dataset utils: {e}")
        return False
    
    try:
        from utils.losses import CombinedLoss
        print("✓ Loss functions imported successfully")
    except Exception as e:
        print(f"✗ Error importing losses: {e}")
        return False
    
    try:
        from utils.metrics import calculate_psnr, calculate_ssim
        print("✓ Metrics imported successfully")
    except Exception as e:
        print(f"✗ Error importing metrics: {e}")
        return False
    
    return True


def test_model_creation():
    """Test if model can be created"""
    print("\nTesting model creation...")
    
    try:
        from models.enhancement_model import UnderwaterEnhancementModel
        import torch
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = UnderwaterEnhancementModel().to(device)
        
        # Test forward pass
        dummy_input = torch.randn(1, 3, 256, 256).to(device)
        with torch.no_grad():
            output = model(dummy_input)
        
        print(f"✓ Model created successfully on {device}")
        print(f"  Input shape: {dummy_input.shape}")
        print(f"  Output shape: {output.shape}")
        print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        return True
    except Exception as e:
        print(f"✗ Error creating model: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_dataset():
    """Test if dataset can be created"""
    print("\nTesting dataset creation...")
    
    try:
        from utils.dataset_utils import SyntheticUnderwaterDataset
        
        dataset = SyntheticUnderwaterDataset(num_samples=5, image_size=(256, 256))
        degraded, clear = dataset[0]
        
        print(f"✓ Dataset created successfully")
        print(f"  Dataset size: {len(dataset)}")
        print(f"  Degraded image shape: {degraded.shape}")
        print(f"  Clear image shape: {clear.shape}")
        
        return True
    except Exception as e:
        print(f"✗ Error creating dataset: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_loss_function():
    """Test if loss function works"""
    print("\nTesting loss function...")
    
    try:
        from utils.losses import CombinedLoss
        import torch
        
        criterion = CombinedLoss()
        pred = torch.rand(2, 3, 256, 256)
        target = torch.rand(2, 3, 256, 256)
        
        loss, loss_dict = criterion(pred, target)
        
        print(f"✓ Loss function works")
        print(f"  Total loss: {loss.item():.4f}")
        print(f"  Loss components: {loss_dict}")
        
        return True
    except Exception as e:
        print(f"✗ Error with loss function: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("=" * 60)
    print("Underwater Image Enhancement System - Setup Test")
    print("=" * 60)
    
    results = []
    
    results.append(("Imports", test_imports()))
    if results[-1][1]:
        results.append(("Model Creation", test_model_creation()))
        results.append(("Dataset", test_dataset()))
        results.append(("Loss Function", test_loss_function()))
    
    print("\n" + "=" * 60)
    print("Test Results:")
    print("=" * 60)
    
    for test_name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{test_name}: {status}")
    
    all_passed = all(result[1] for result in results)
    
    if all_passed:
        print("\n✓ All tests passed! System is ready to use.")
        print("\nNext steps:")
        print("1. Generate sample data: python demo.py --create-samples")
        print("2. Train model: python train.py --epochs 50")
        print("3. Enhance images: python inference.py --checkpoint checkpoints/best_model.pth --input <image>")
    else:
        print("\n✗ Some tests failed. Please check the errors above.")
        print("Make sure all dependencies are installed: pip install -r requirements.txt")
    
    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)

