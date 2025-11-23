"""
Inference Script for Underwater Image Enhancement
Processes single images or directories of images
"""

import os
import torch
import argparse
import numpy as np
from PIL import Image
import cv2
from tqdm import tqdm

from models.enhancement_model import UnderwaterEnhancementModel


def load_model(checkpoint_path, device):
    """Load trained model from checkpoint"""
    model = UnderwaterEnhancementModel(in_channels=3, out_channels=3)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    return model


def preprocess_image(image_path, image_size=(256, 256)):
    """Preprocess image for inference"""
    # Load image
    if isinstance(image_path, str):
        img = Image.open(image_path).convert('RGB')
    else:
        img = image_path
    
    # Resize if needed
    original_size = img.size
    img = img.resize(image_size)
    
    # Convert to numpy and normalize
    img_array = np.array(img).astype(np.float32) / 255.0
    
    # Convert to tensor
    img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).float()
    img_tensor = img_tensor.unsqueeze(0)  # Add batch dimension
    
    return img_tensor, original_size


def postprocess_image(tensor, original_size=None):
    """Postprocess model output to image"""
    # Remove batch dimension and convert to numpy
    img_array = tensor.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
    
    # Clamp values
    img_array = np.clip(img_array, 0, 1)
    
    # Convert to uint8
    img_array = (img_array * 255).astype(np.uint8)
    
    # Convert to PIL Image
    img = Image.fromarray(img_array)
    
    # Resize to original size if provided
    if original_size:
        img = img.resize(original_size, Image.LANCZOS)
    
    return img


def enhance_image(model, image_path, device, image_size=(256, 256), save_path=None):
    """Enhance a single image"""
    # Preprocess
    img_tensor, original_size = preprocess_image(image_path, image_size)
    img_tensor = img_tensor.to(device)
    
    # Inference
    with torch.no_grad():
        enhanced_tensor = model(img_tensor)
    
    # Postprocess
    enhanced_image = postprocess_image(enhanced_tensor, original_size)
    
    # Save if path provided
    if save_path:
        enhanced_image.save(save_path)
        print(f'Enhanced image saved to {save_path}')
    
    return enhanced_image


def enhance_directory(model, input_dir, output_dir, device, image_size=(256, 256)):
    """Enhance all images in a directory"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all image files
    image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    image_files = [f for f in os.listdir(input_dir) 
                   if f.lower().endswith(image_extensions)]
    
    print(f'Found {len(image_files)} images to enhance')
    
    for image_file in tqdm(image_files, desc='Enhancing images'):
        input_path = os.path.join(input_dir, image_file)
        output_path = os.path.join(output_dir, f'enhanced_{image_file}')
        
        try:
            enhance_image(model, input_path, device, image_size, output_path)
        except Exception as e:
            print(f'Error processing {image_file}: {e}')


def enhance_video(model, video_path, output_path, device, image_size=(256, 256)):
    """Enhance video frame by frame"""
    cap = cv2.VideoCapture(video_path)
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f'Processing video: {frame_count} frames')
    
    with tqdm(total=frame_count, desc='Enhancing video') as pbar:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_pil = Image.fromarray(frame_rgb)
            
            # Enhance frame
            enhanced_pil = enhance_image(model, frame_pil, device, image_size)
            
            # Convert back to BGR
            enhanced_array = np.array(enhanced_pil)
            enhanced_bgr = cv2.cvtColor(enhanced_array, cv2.COLOR_RGB2BGR)
            
            # Resize to original dimensions
            enhanced_bgr = cv2.resize(enhanced_bgr, (width, height))
            
            # Write frame
            out.write(enhanced_bgr)
            
            pbar.update(1)
    
    cap.release()
    out.release()
    print(f'Enhanced video saved to {output_path}')


def main():
    parser = argparse.ArgumentParser(description='Underwater Image Enhancement Inference')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--input', type=str, required=True, help='Input image, directory, or video')
    parser.add_argument('--output', type=str, default=None, help='Output path')
    parser.add_argument('--image-size', type=int, default=256, help='Processing image size')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='Device')
    
    args = parser.parse_args()
    
    # Setup device
    device = torch.device(args.device)
    print(f'Using device: {device}')
    
    # Load model
    print(f'Loading model from {args.checkpoint}...')
    model = load_model(args.checkpoint, device)
    print('Model loaded successfully!')
    
    # Determine input type
    if os.path.isfile(args.input):
        # Single file
        if args.input.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
            # Video file
            output_path = args.output or args.input.replace('.', '_enhanced.')
            enhance_video(model, args.input, output_path, device, (args.image_size, args.image_size))
        else:
            # Image file
            output_path = args.output or args.input.replace('.', '_enhanced.')
            enhance_image(model, args.input, device, (args.image_size, args.image_size), output_path)
    elif os.path.isdir(args.input):
        # Directory
        output_dir = args.output or os.path.join(args.input, 'enhanced')
        enhance_directory(model, args.input, output_dir, device, (args.image_size, args.image_size))
    else:
        print(f'Error: Input path {args.input} does not exist')
        return


if __name__ == '__main__':
    main()

