"""
Script to install PyTorch with CUDA support for RTX 4050
Run this script to fix the GPU detection issue
"""

import subprocess
import sys

def check_cuda_available():
    """Check if CUDA is available in current PyTorch installation"""
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False

def install_pytorch_cuda():
    """Install PyTorch with CUDA 11.8 support"""
    print("=" * 60)
    print("Installing PyTorch with CUDA Support")
    print("=" * 60)
    print("\nThis will:")
    print("1. Uninstall current PyTorch (CPU-only version)")
    print("2. Install PyTorch with CUDA 11.8 support")
    print("3. Verify the installation")
    print("\nThis may take a few minutes...")
    print()
    
    # Uninstall current PyTorch
    print("Step 1: Uninstalling current PyTorch...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "uninstall", "torch", "torchvision", "torchaudio", "-y"])
        print("✓ Uninstalled successfully")
    except subprocess.CalledProcessError as e:
        print(f"⚠ Warning during uninstall: {e}")
    
    print("\nStep 2: Installing PyTorch with CUDA 11.8...")
    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", 
            "torch", "torchvision", "torchaudio",
            "--index-url", "https://download.pytorch.org/whl/cu118"
        ])
        print("✓ Installed successfully")
    except subprocess.CalledProcessError as e:
        print(f"✗ Installation failed: {e}")
        print("\nTrying alternative CUDA 12.1 installation...")
        try:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install",
                "torch", "torchvision", "torchaudio",
                "--index-url", "https://download.pytorch.org/whl/cu121"
            ])
            print("✓ Installed with CUDA 12.1")
        except subprocess.CalledProcessError as e2:
            print(f"✗ Alternative installation also failed: {e2}")
            return False
    
    print("\nStep 3: Verifying installation...")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✓ CUDA is now available!")
            print(f"  CUDA Version: {torch.version.cuda}")
            print(f"  GPU Count: {torch.cuda.device_count()}")
            print(f"  GPU Name: {torch.cuda.get_device_name(0)}")
            print("\n" + "=" * 60)
            print("SUCCESS! Your RTX 4050 is now detected.")
            print("=" * 60)
            return True
        else:
            print("⚠ CUDA is still not available.")
            print("\nPossible issues:")
            print("1. NVIDIA drivers not installed or outdated")
            print("2. GPU not detected by system")
            print("3. CUDA toolkit not installed")
            print("\nTry running 'nvidia-smi' in command prompt to check GPU detection.")
            return False
    except ImportError:
        print("✗ Failed to import torch after installation")
        return False

if __name__ == "__main__":
    print("\nChecking current PyTorch installation...")
    if check_cuda_available():
        print("✓ CUDA is already available! No need to reinstall.")
        import torch
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("✗ CUDA is not available (CPU-only PyTorch detected)")
        print()
        response = input("Do you want to install PyTorch with CUDA support? (y/n): ")
        if response.lower() in ['y', 'yes']:
            success = install_pytorch_cuda()
            if not success:
                print("\n" + "=" * 60)
                print("Installation completed but CUDA is still not available.")
                print("Please check:")
                print("1. NVIDIA drivers are installed (run 'nvidia-smi')")
                print("2. Restart your computer after driver installation")
                print("3. Verify GPU is detected in Device Manager")
                print("=" * 60)
        else:
            print("Installation cancelled.")








