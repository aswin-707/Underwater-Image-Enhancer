# Installing PyTorch with CUDA Support for RTX 4050

## Quick Fix

Your RTX 4050 GPU is not being detected because PyTorch was installed without CUDA support. Follow these steps:

## Step 1: Uninstall Current PyTorch

```bash
pip uninstall torch torchvision torchaudio
```

## Step 2: Install PyTorch with CUDA 11.8 Support

For Windows with CUDA 11.8 (recommended for RTX 4050):

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## Step 3: Verify Installation

```bash
python -c "import torch; print('CUDA Available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```

You should see:
```
CUDA Available: True
GPU: NVIDIA GeForce RTX 4050
```

## Alternative: CUDA 12.1

If you have CUDA 12.1 installed:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

## Prerequisites

1. **NVIDIA Drivers**: Download from [NVIDIA website](https://www.nvidia.com/Download/index.aspx)
   - Search for "RTX 4050" or "GeForce RTX 40 Series"
   - Install the latest Game Ready or Studio drivers

2. **CUDA Toolkit** (Optional, but recommended):
   - Download from [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)
   - Version 11.8 or 12.1 recommended

## Verify GPU Detection

After installation, run:

```bash
nvidia-smi
```

This should show your RTX 4050 GPU information.

## Troubleshooting

### "CUDA not available" after installation

1. **Restart your computer** after installing drivers
2. **Check NVIDIA drivers**: `nvidia-smi` should work
3. **Verify PyTorch CUDA**: Run the verification command above
4. **Check CUDA version compatibility**: RTX 4050 supports CUDA 11.0+

### Still not working?

1. Check if GPU is enabled in BIOS
2. Verify GPU is detected in Device Manager
3. Try reinstalling NVIDIA drivers
4. Check Windows updates

## Performance After Fix

Once CUDA is working:
- **Small images** (512x512): ~5-10 seconds
- **Medium images** (1024x1024): ~15-30 seconds  
- **Large images** (2048x2048): ~1-3 minutes
- **4K images**: ~3-10 minutes

Much faster than CPU processing!








