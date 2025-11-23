# AI-Based Underwater Image Enhancement System for Increased Maritime Security

A complete desktop application with GUI for enhancing underwater images to improve visibility and detection capabilities for maritime security applications.

## Features

### Desktop GUI Application
- **User-Friendly Interface**: Modern PyQt5-based desktop application
- **Multiple Enhancement Methods**: 
  - Color Correction
  - Contrast Enhancement (CLAHE)
  - White Balance + Color Correction
  - Fusion-based Enhancement
  - Deep Learning Enhancement (U-Net)
- **Side-by-Side Comparison**: View original and enhanced images simultaneously
- **Progress Tracking**: Real-time progress bar during enhancement
- **Easy Save/Export**: Save enhanced images in multiple formats (PNG, JPEG)

### Deep Learning Capabilities
- **Deep Learning Model**: U-Net architecture with additional enhancement layers
- **Synthetic Data Generation**: Automatic generation of training data with realistic underwater effects
- **Multiple Loss Functions**: Combined L1, L2, perceptual, and SSIM losses
- **Real-time Inference**: Fast image and video enhancement
- **Comprehensive Metrics**: PSNR and SSIM evaluation

## Project Structure

```
.
├── models/
│   └── enhancement_model.py    # U-Net based enhancement model
├── utils/
│   ├── dataset_utils.py        # Dataset generation and loaders
│   ├── enhancement_algorithms.py  # Traditional enhancement algorithms
│   ├── losses.py               # Loss functions
│   └── metrics.py              # Evaluation metrics
├── gui_app.py                  # Main GUI application (PyQt5)
├── main.py                     # Application entry point
├── train.py                    # Training script
├── inference.py                # Inference script
├── demo.py                     # Demo and visualization
├── requirements.txt            # Dependencies
└── README.md                   # This file
```

## Installation

1. Clone or download this repository

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Quick Start - GUI Application

### Launch the Desktop Application

Run the GUI application:

```bash
python main.py
```

Or directly:

```bash
python gui_app.py
```

### Using the GUI

1. **Upload Image**: Click "Upload Image" button and select an underwater image (JPEG/PNG formats supported)
2. **Select Enhancement Method**: Choose from the dropdown:
   - Color Correction
   - Contrast Enhancement
   - White Balance + Color Correction
   - Fusion-based Enhancement
   - Deep Learning Enhancement (requires trained model)
3. **Enhance**: Click "Enhance Image" button and wait for processing
4. **Compare**: View original and enhanced images side-by-side
5. **Save**: Click "Save Enhanced Image" to export the result

### Enhancement Methods

- **Color Correction**: Enhances color saturation and brightness
- **Contrast Enhancement (CLAHE)**: Improves contrast using adaptive histogram equalization
- **White Balance + Color Correction**: Combines white balance correction with color enhancement
- **Fusion-based Enhancement**: Combines multiple techniques for optimal results
- **Deep Learning Enhancement**: Uses trained U-Net model (requires model checkpoint)

## Usage

### GUI Application (Recommended)

The easiest way to use the system is through the desktop GUI application:

```bash
python main.py
```

**Features:**
- Upload underwater images (JPEG/PNG)
- Select enhancement method from dropdown
- View original vs enhanced side-by-side
- Save enhanced images
- Progress bar during processing
- Support for both traditional and deep learning methods

### Command Line Usage

### 1. Generate Sample Dataset

Create synthetic underwater images for training:

```bash
python demo.py --create-samples --num-samples 1000
```

### 2. Train the Model

Train the enhancement model:

```bash
python train.py --epochs 50 --batch-size 16 --num-samples 1000
```

For training with real images:

```bash
python train.py --epochs 50 --batch-size 16 --synthetic False --degraded-dir path/to/degraded --clear-dir path/to/clear
```

### 3. Enhance Images

Enhance a single image:

```bash
python inference.py --checkpoint checkpoints/best_model.pth --input image.jpg --output enhanced_image.jpg
```

Enhance all images in a directory:

```bash
python inference.py --checkpoint checkpoints/best_model.pth --input images/ --output enhanced_images/
```

Enhance a video:

```bash
python inference.py --checkpoint checkpoints/best_model.pth --input video.mp4 --output enhanced_video.mp4
```

### 4. Demo

Run the demo to see enhancement results:

```bash
python demo.py --create-samples --num-samples 10
python demo.py --checkpoint checkpoints/best_model.pth
```

## Model Architecture

The system uses a U-Net architecture with:
- **Encoder**: 4 downsampling blocks with skip connections
- **Bottleneck**: Feature extraction layer
- **Decoder**: 4 upsampling blocks with skip connections
- **Enhancement Layers**: Additional refinement layers for better results

## Training Details

- **Loss Function**: Combined L1, L2, perceptual (VGG-based), and SSIM losses
- **Optimizer**: Adam with learning rate scheduling
- **Metrics**: PSNR and SSIM for evaluation
- **Data Augmentation**: Synthetic underwater effects (color cast, haze, noise, blur)

## Synthetic Data Generation

The system can generate synthetic underwater images with:
- Blue-green color cast (typical of underwater conditions)
- Haze/fog effects
- Reduced contrast
- Gaussian noise
- Light scattering blur

## Maritime Security Applications

This system can be used for:
- **Underwater Surveillance**: Enhancing visibility of objects and vessels
- **Sonar Image Enhancement**: Improving clarity of sonar readings
- **ROV Footage**: Enhancing remotely operated vehicle camera feeds
- **Port Security**: Improving detection capabilities in underwater port areas
- **Search and Rescue**: Enhancing visibility in search operations

## Performance

The model is designed to:
- Process images in real-time (depending on hardware)
- Maintain high PSNR and SSIM scores
- Preserve important details while removing artifacts
- Work with various underwater conditions

## Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA-capable GPU (recommended for training)
- 4GB+ RAM
- 2GB+ disk space for checkpoints

## License

This project is provided as-is for research and development purposes.

## Contributing

Feel free to submit issues, fork the repository, and create pull requests for any improvements.

## Citation

If you use this system in your research, please cite:

```
AI-Based Underwater Image Enhancement System for Increased Maritime Security
```

## Contact

For questions or support, please open an issue in the repository.

