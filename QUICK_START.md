# Quick Start Guide - GUI Application

## Installation

1. **Install Python 3.8+** (if not already installed)

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

### Method 1: Using main.py (Recommended)
```bash
python main.py
```

### Method 2: Direct launch
```bash
python gui_app.py
```

## Step-by-Step Usage

### 1. Launch the Application
- Run `python main.py`
- The GUI window will open

### 2. Upload an Image
- Click the **"📁 Upload Image"** button
- Select an underwater image file (JPEG or PNG format)
- The original image will appear on the left side

### 3. Select Enhancement Method
Choose from the dropdown menu:
- **Color Correction**: Enhances color saturation
- **Contrast Enhancement**: Improves contrast using CLAHE
- **White Balance + Color Correction**: Combines white balance and color correction
- **Fusion-based Enhancement**: Combines multiple techniques (Recommended)
- **Deep Learning Enhancement**: Uses trained U-Net model (requires model checkpoint)

### 4. Enhance the Image
- Click the **"✨ Enhance Image"** button
- Wait for processing (progress bar will show status)
- The enhanced image will appear on the right side

### 5. Save the Result
- Click the **"💾 Save Enhanced Image"** button
- Choose save location and filename
- Select format (PNG or JPEG)
- Click Save

## Tips

1. **Best Results**: Try "Fusion-based Enhancement" first for best overall results
2. **Deep Learning**: If you have a trained model checkpoint, place it in:
   - `checkpoints/best_model.pth` or
   - `checkpoints/model.pth` or
   - `best_model.pth` or
   - `model.pth`
3. **Image Formats**: Supports JPEG, PNG, BMP, and TIFF formats
4. **Output Folder**: Enhanced images are saved to `output/` folder by default

## Troubleshooting

### Application won't start
- Ensure PyQt5 is installed: `pip install PyQt5`
- Check Python version: `python --version` (should be 3.8+)

### Deep Learning option not available
- This is normal if no model checkpoint is found
- Traditional methods (Color Correction, CLAHE, Fusion) work without a model
- Train a model first using `train.py` to enable Deep Learning Enhancement

### Image won't load
- Check that the file is a valid image format (JPEG/PNG)
- Ensure the file is not corrupted
- Try a different image file

### Enhancement is slow
- Deep Learning Enhancement requires GPU for best performance
- Traditional methods are faster and work on CPU
- Large images take longer to process

## System Requirements

- **OS**: Windows, macOS, or Linux
- **Python**: 3.8 or higher
- **RAM**: 4GB minimum (8GB recommended)
- **GPU**: Optional but recommended for Deep Learning Enhancement
- **Disk Space**: 500MB for application + model checkpoints

## Next Steps

- Train your own model: See `train.py` for training instructions
- Batch processing: Use `inference.py` for processing multiple images
- Customize algorithms: Edit `utils/enhancement_algorithms.py`

