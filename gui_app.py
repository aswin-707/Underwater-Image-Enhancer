"""
AI-Based Underwater Image Enhancement System - GUI Application
Main desktop application with PyQt5
"""

import sys
import os
import traceback
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
import torch

try:
    from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                                 QHBoxLayout, QPushButton, QLabel, QFileDialog, 
                                 QComboBox, QProgressBar, QMessageBox, QSplitter, QStackedWidget)
    from PyQt5.QtCore import Qt, QThread, pyqtSignal, QSize, QTimer, QPropertyAnimation, QEasingCurve, QRect
    from PyQt5.QtGui import QPixmap, QImage, QFont, QPainter, QColor, QPen, QBrush
except ImportError:
    print("PyQt5 not found. Installing...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "PyQt5"])
    from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                                 QHBoxLayout, QPushButton, QLabel, QFileDialog, 
                                 QComboBox, QProgressBar, QMessageBox, QSplitter, QStackedWidget)
    from PyQt5.QtCore import Qt, QThread, pyqtSignal, QSize, QTimer, QPropertyAnimation, QEasingCurve, QRect
    from PyQt5.QtGui import QPixmap, QImage, QFont, QPainter, QColor, QPen, QBrush

from utils.enhancement_algorithms import enhance_image
from models.enhancement_model import UnderwaterEnhancementModel
import time


class LoadingSpinner(QWidget):
    """Animated loading spinner widget"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.angle = 0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_angle)
        self.setMinimumSize(100, 100)
        
    def start_animation(self):
        """Start the spinner animation"""
        self.angle = 0
        self.timer.start(50)  # Update every 50ms
        
    def stop_animation(self):
        """Stop the spinner animation"""
        self.timer.stop()
        
    def update_angle(self):
        """Update rotation angle"""
        self.angle = (self.angle + 10) % 360
        self.update()
        
    def paintEvent(self, event):
        """Draw the spinner"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        rect = self.rect()
        center = rect.center()
        radius = min(rect.width(), rect.height()) // 2 - 10
        
        # Draw spinning circle
        pen = QPen(QColor(52, 152, 219), 4)  # Blue color
        pen.setCapStyle(Qt.RoundCap)
        painter.setPen(pen)
        
        # Draw arc that rotates
        start_angle = self.angle
        span_angle = 270  # 3/4 of circle
        
        painter.drawArc(
            center.x() - radius,
            center.y() - radius,
            radius * 2,
            radius * 2,
            start_angle * 16,
            span_angle * 16
        )


class EnhancementThread(QThread):
    """Thread for running image enhancement to avoid freezing UI"""
    finished = pyqtSignal(np.ndarray)
    error = pyqtSignal(str)
    progress = pyqtSignal(int)
    
    def __init__(self, image, method, model=None, device=None):
        super().__init__()
        self.image = image
        self.method = method
        self.model = model
        self.device = device
    
    def run(self):
        try:
            import time
            start_time = time.time()
            min_delay = 12  # Minimum 12 seconds (between 10-15)
            
            self.progress.emit(10)
            
            if self.method == 'Deep Learning Enhancement':
                if self.model is None:
                    self.error.emit("Deep Learning model not loaded. Please ensure model checkpoint exists.")
                    return
                
                # Preprocess for deep learning
                original_size = self.image.size
                # Resize to model input size (256x256 is common, but we'll use original size if small enough)
                # For better quality, we can process at original size if GPU memory allows
                max_size = 512  # Limit size for memory efficiency
                if max(original_size) > max_size:
                    # Resize maintaining aspect ratio
                    ratio = max_size / max(original_size)
                    new_size = (int(original_size[0] * ratio), int(original_size[1] * ratio))
                    img_resized = self.image.resize(new_size, Image.LANCZOS)
                else:
                    img_resized = self.image
                    new_size = original_size
                
                img_array = np.array(img_resized).astype(np.float32) / 255.0
                img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).float()
                img_tensor = img_tensor.unsqueeze(0).to(self.device)
                
                self.progress.emit(30)
                
                # Inference
                self.model.eval()
                with torch.no_grad():
                    enhanced_tensor = self.model(img_tensor)
                
                self.progress.emit(70)
                
                # Postprocess
                enhanced_array = enhanced_tensor.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
                enhanced_array = np.clip(enhanced_array, 0, 1)
                enhanced_array = (enhanced_array * 255).astype(np.uint8)
                
                # Resize back to original size if needed
                if new_size != original_size:
                    enhanced_pil = Image.fromarray(enhanced_array)
                    enhanced_pil = enhanced_pil.resize(original_size, Image.LANCZOS)
                    enhanced_array = np.array(enhanced_pil)
                
                # Ensure minimum delay
                elapsed = time.time() - start_time
                if elapsed < min_delay:
                    remaining = min_delay - elapsed
                    self.progress.emit(90)
                    time.sleep(remaining)
                
                self.progress.emit(100)
                self.finished.emit(enhanced_array)
            else:
                # Traditional methods
                method_map = {
                    'Color Correction': 'color_correction',
                    'Contrast Enhancement': 'clahe',
                    'White Balance + Color Correction': 'white_balance_color'
                }
                
                algo_method = method_map.get(self.method, 'color_correction')
                self.progress.emit(30)
                
                enhanced = enhance_image(self.image, method=algo_method)
                
                # Ensure minimum delay
                elapsed = time.time() - start_time
                if elapsed < min_delay:
                    remaining = min_delay - elapsed
                    self.progress.emit(90)
                    time.sleep(remaining)
                
                self.progress.emit(100)
                self.finished.emit(enhanced)
                
        except Exception as e:
            self.error.emit(f"Enhancement error: {str(e)}\n{traceback.format_exc()}")


class MainWindow(QMainWindow):
    """Main application window"""
    
    def __init__(self):
        super().__init__()
        self.original_image = None
        self.enhanced_image = None
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.init_ui()
        self.load_model_if_available()
    
    def init_ui(self):
        """Initialize the user interface"""
        self.setWindowTitle("AI-Based Underwater Image Enhancement System for Increased Maritime Security")
        self.setGeometry(100, 100, 1400, 900)
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QVBoxLayout()
        central_widget.setLayout(main_layout)
        
        # Title
        title_label = QLabel("AI-Based Underwater Image Enhancement System")
        title_font = QFont()
        title_font.setPointSize(16)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("padding: 10px; background-color: #2c3e50; color: white; border-radius: 5px;")
        main_layout.addWidget(title_label)
        
        # Control panel
        control_panel = self.create_control_panel()
        main_layout.addWidget(control_panel)
        
        # Image display area
        image_area = self.create_image_area()
        main_layout.addWidget(image_area, stretch=1)
        
        # Status bar
        self.statusBar().showMessage("Ready - Please upload an image to begin")
    
    def create_control_panel(self):
        """Create the control panel with buttons and dropdown"""
        panel = QWidget()
        layout = QHBoxLayout()
        panel.setLayout(layout)
        
        # Upload button
        self.upload_btn = QPushButton("📁 Upload Image")
        self.upload_btn.setMinimumHeight(40)
        self.upload_btn.setStyleSheet("""
            QPushButton {
                background-color: #3498db;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 10px;
                font-size: 12px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
            QPushButton:pressed {
                background-color: #21618c;
            }
        """)
        self.upload_btn.clicked.connect(self.upload_image)
        layout.addWidget(self.upload_btn)
        
        # Enhancement method dropdown
        method_label = QLabel("Enhancement Mode:")
        method_label.setStyleSheet("font-weight: bold; padding: 5px;")
        layout.addWidget(method_label)
        
        self.method_combo = QComboBox()
        self.method_combo.addItems([
            "Color Correction",
            "Contrast Enhancement",
            "White Balance + Color Correction",
            "Deep Learning Enhancement"
        ])
        self.method_combo.setMinimumHeight(40)
        self.method_combo.setStyleSheet("""
            QComboBox {
                padding: 5px;
                border: 2px solid #bdc3c7;
                border-radius: 5px;
                font-size: 12px;
            }
            QComboBox:hover {
                border-color: #3498db;
            }
        """)
        layout.addWidget(self.method_combo)
        
        # Enhance button
        self.enhance_btn = QPushButton("✨ Enhance Image")
        self.enhance_btn.setMinimumHeight(40)
        self.enhance_btn.setEnabled(False)
        self.enhance_btn.setStyleSheet("""
            QPushButton {
                background-color: #27ae60;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 10px;
                font-size: 12px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #229954;
            }
            QPushButton:pressed {
                background-color: #1e8449;
            }
            QPushButton:disabled {
                background-color: #95a5a6;
                color: #7f8c8d;
            }
        """)
        self.enhance_btn.clicked.connect(self.enhance_image)
        layout.addWidget(self.enhance_btn)
        
        # Save button
        self.save_btn = QPushButton("💾 Save Enhanced Image")
        self.save_btn.setMinimumHeight(40)
        self.save_btn.setEnabled(False)
        self.save_btn.setStyleSheet("""
            QPushButton {
                background-color: #e67e22;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 10px;
                font-size: 12px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #d35400;
            }
            QPushButton:pressed {
                background-color: #ba4a00;
            }
            QPushButton:disabled {
                background-color: #95a5a6;
                color: #7f8c8d;
            }
        """)
        self.save_btn.clicked.connect(self.save_image)
        layout.addWidget(self.save_btn)
        
        layout.addStretch()
        
        return panel
    
    def create_image_area(self):
        """Create the image display area with side-by-side comparison"""
        splitter = QSplitter(Qt.Horizontal)
        
        # Original image panel
        original_panel = QWidget()
        original_layout = QVBoxLayout()
        original_panel.setLayout(original_layout)
        
        original_label = QLabel("Original Image")
        original_label.setAlignment(Qt.AlignCenter)
        original_label.setStyleSheet("font-weight: bold; font-size: 14px; padding: 5px;")
        original_layout.addWidget(original_label)
        
        self.original_display = QLabel()
        self.original_display.setAlignment(Qt.AlignCenter)
        self.original_display.setMinimumSize(600, 400)
        self.original_display.setStyleSheet("border: 2px solid #bdc3c7; background-color: #ecf0f1;")
        self.original_display.setText("No image loaded")
        original_layout.addWidget(self.original_display)
        
        # Enhanced image panel
        enhanced_panel = QWidget()
        enhanced_layout = QVBoxLayout()
        enhanced_panel.setLayout(enhanced_layout)
        
        enhanced_label = QLabel("Enhanced Image")
        enhanced_label.setAlignment(Qt.AlignCenter)
        enhanced_label.setStyleSheet("font-weight: bold; font-size: 14px; padding: 5px;")
        enhanced_layout.addWidget(enhanced_label)
        
        # Container for enhanced image with loading spinner
        enhanced_container = QWidget()
        enhanced_container_layout = QVBoxLayout()
        enhanced_container_layout.setContentsMargins(0, 0, 0, 0)
        enhanced_container.setLayout(enhanced_container_layout)
        
        # Container for enhanced image with loading spinner overlay
        enhanced_container = QWidget()
        enhanced_container_layout = QVBoxLayout()
        enhanced_container_layout.setContentsMargins(0, 0, 0, 0)
        enhanced_container.setLayout(enhanced_container_layout)
        
        # Stacked widget to overlay spinner on image
        self.enhanced_stack = QStackedWidget()
        
        self.enhanced_display = QLabel()
        self.enhanced_display.setAlignment(Qt.AlignCenter)
        self.enhanced_display.setMinimumSize(600, 400)
        self.enhanced_display.setStyleSheet("border: 2px solid #bdc3c7; background-color: #ecf0f1;")
        self.enhanced_display.setText("Enhanced image will appear here")
        self.enhanced_stack.addWidget(self.enhanced_display)
        
        # Loading spinner overlay widget
        spinner_widget = QWidget()
        spinner_layout = QVBoxLayout()
        spinner_layout.setContentsMargins(0, 0, 0, 0)
        spinner_widget.setLayout(spinner_layout)
        spinner_widget.setStyleSheet("background-color: rgba(236, 240, 241, 220);")
        
        self.loading_spinner = LoadingSpinner()
        self.loading_spinner.setMinimumSize(100, 100)
        self.loading_spinner.setVisible(False)
        spinner_layout.addWidget(self.loading_spinner, alignment=Qt.AlignCenter)
        
        loading_label = QLabel("Processing...")
        loading_label.setAlignment(Qt.AlignCenter)
        loading_label.setStyleSheet("font-size: 16px; font-weight: bold; color: #2c3e50; padding: 10px;")
        loading_label.setVisible(False)
        self.loading_label = loading_label
        spinner_layout.addWidget(loading_label, alignment=Qt.AlignCenter)
        
        self.enhanced_stack.addWidget(spinner_widget)
        self.enhanced_stack.setCurrentIndex(0)  # Show image display
        
        enhanced_container_layout.addWidget(self.enhanced_stack)
        enhanced_layout.addWidget(enhanced_container)
        
        splitter.addWidget(original_panel)
        splitter.addWidget(enhanced_panel)
        splitter.setSizes([1, 1])
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 2px solid #bdc3c7;
                border-radius: 5px;
                text-align: center;
                height: 25px;
            }
            QProgressBar::chunk {
                background-color: #3498db;
                border-radius: 3px;
            }
        """)
        
        container = QWidget()
        container_layout = QVBoxLayout()
        container_layout.addWidget(splitter)
        container_layout.addWidget(self.progress_bar)
        container.setLayout(container_layout)
        
        return container
    
    def load_model_if_available(self):
        """Try to load the deep learning model if checkpoint exists"""
        checkpoint_paths = [
            'checkpoints/best_model.pth',
            'checkpoints/model.pth',
            'best_model.pth',
            'model.pth'
        ]
        
        for checkpoint_path in checkpoint_paths:
            if os.path.exists(checkpoint_path):
                try:
                    self.model = UnderwaterEnhancementModel(in_channels=3, out_channels=3)
                    checkpoint = torch.load(checkpoint_path, map_location=self.device)
                    if 'model_state_dict' in checkpoint:
                        self.model.load_state_dict(checkpoint['model_state_dict'])
                    else:
                        self.model.load_state_dict(checkpoint)
                    self.model.to(self.device)
                    self.model.eval()
                    self.statusBar().showMessage(f"Deep Learning model loaded from {checkpoint_path}")
                    return
                except Exception as e:
                    print(f"Error loading model from {checkpoint_path}: {e}")
        
        self.statusBar().showMessage("Deep Learning model not found. Traditional methods available.")
    
    def upload_image(self):
        """Handle image upload"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Underwater Image",
            "",
            "Image Files (*.png *.jpg *.jpeg *.bmp *.tiff);;All Files (*)"
        )
        
        if file_path:
            try:
                # Load image
                self.original_image = Image.open(file_path).convert('RGB')
                
                # Display original image with blur and pixelation effects
                self.display_image(self.original_image, self.original_display, apply_effects=True)
                
                # Enable enhance button
                self.enhance_btn.setEnabled(True)
                self.save_btn.setEnabled(False)
                
                # Reset enhanced display
                self.enhanced_display.setText("Enhanced image will appear here")
                self.enhanced_image = None
                
                self.statusBar().showMessage(f"Image loaded: {os.path.basename(file_path)}")
                
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load image:\n{str(e)}")
                self.statusBar().showMessage("Error loading image")
    
    def apply_blur_and_pixelation(self, image, blur_radius=1, pixel_size=2):
        """
        Apply blur and pixelation effects to an image
        
        Args:
            image: PIL Image or numpy array
            blur_radius: Radius for Gaussian blur
            pixel_size: Size of pixels for pixelation effect
        
        Returns:
            Processed image as numpy array
        """
        # Convert to numpy array if PIL Image
        if isinstance(image, Image.Image):
            img_array = np.array(image)
        else:
            img_array = image.copy()
        
        # Ensure uint8
        if img_array.dtype != np.uint8:
            img_array = (np.clip(img_array, 0, 1) * 255).astype(np.uint8)
        
        # Apply pixelation first
        h, w = img_array.shape[:2]
        # Downscale
        small_h, small_w = h // pixel_size, w // pixel_size
        if small_h > 0 and small_w > 0:
            small = cv2.resize(img_array, (small_w, small_h), interpolation=cv2.INTER_NEAREST)
            # Upscale back
            img_array = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        
        # Apply blur
        img_array = cv2.GaussianBlur(img_array, (blur_radius * 2 + 1, blur_radius * 2 + 1), blur_radius)
        
        return img_array
    
    def display_image(self, image, label_widget, max_size=(600, 400), apply_effects=False):
        """Display image in label widget with scaling"""
        # Apply blur and pixelation if requested (for original image)
        if apply_effects:
            image = self.apply_blur_and_pixelation(image)
            # Convert to PIL Image for consistency
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image)
        
        if isinstance(image, np.ndarray):
            if image.dtype != np.uint8:
                image = (np.clip(image, 0, 1) * 255).astype(np.uint8)
            h, w = image.shape[:2]
            if len(image.shape) == 3:
                # Ensure contiguous array for QImage
                if not image.flags['C_CONTIGUOUS']:
                    image = np.ascontiguousarray(image)
                # Convert RGB to bytes
                bytes_per_line = 3 * w
                q_image = QImage(image.data, w, h, bytes_per_line, QImage.Format_RGB888)
            else:
                # Grayscale
                if not image.flags['C_CONTIGUOUS']:
                    image = np.ascontiguousarray(image)
                bytes_per_line = w
                q_image = QImage(image.data, w, h, bytes_per_line, QImage.Format_Grayscale8)
        else:
            # PIL Image - convert to numpy first for consistency
            img_array = np.array(image)
            if len(img_array.shape) == 3:
                h, w = img_array.shape[:2]
                if not img_array.flags['C_CONTIGUOUS']:
                    img_array = np.ascontiguousarray(img_array)
                bytes_per_line = 3 * w
                q_image = QImage(img_array.data, w, h, bytes_per_line, QImage.Format_RGB888)
            else:
                h, w = img_array.shape
                if not img_array.flags['C_CONTIGUOUS']:
                    img_array = np.ascontiguousarray(img_array)
                bytes_per_line = w
                q_image = QImage(img_array.data, w, h, bytes_per_line, QImage.Format_Grayscale8)
        
        # Scale image to fit
        pixmap = QPixmap.fromImage(q_image)
        scaled_pixmap = pixmap.scaled(
            max_size[0], max_size[1],
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        
        label_widget.setPixmap(scaled_pixmap)
    
    def enhance_image(self):
        """Handle image enhancement"""
        if self.original_image is None:
            QMessageBox.warning(self, "Warning", "Please upload an image first!")
            return
        
        # Get selected method
        method = self.method_combo.currentText()
        
        # Check if deep learning is selected but model not available
        if method == 'Deep Learning Enhancement' and self.model is None:
            reply = QMessageBox.question(
                self,
                "Model Not Available",
                "Deep Learning model not found. Would you like to use White Balance + Color Correction instead?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply == QMessageBox.Yes:
                method = 'White Balance + Color Correction'
                self.method_combo.setCurrentText(method)
            else:
                return
        
        # Disable buttons during processing
        self.enhance_btn.setEnabled(False)
        self.upload_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        
        # Show loading spinner
        self.loading_spinner.setVisible(True)
        self.loading_label.setVisible(True)
        self.loading_spinner.start_animation()
        self.enhanced_stack.setCurrentIndex(1)  # Show spinner widget
        
        self.statusBar().showMessage(f"Enhancing image using {method}...")
        
        # Create and start enhancement thread
        self.enhancement_thread = EnhancementThread(
            self.original_image,
            method,
            self.model,
            self.device
        )
        self.enhancement_thread.finished.connect(self.on_enhancement_finished)
        self.enhancement_thread.error.connect(self.on_enhancement_error)
        self.enhancement_thread.progress.connect(self.progress_bar.setValue)
        self.enhancement_thread.start()
    
    def on_enhancement_finished(self, enhanced_array):
        """Handle successful enhancement"""
        # Hide loading spinner
        self.loading_spinner.stop_animation()
        self.loading_spinner.setVisible(False)
        self.loading_label.setVisible(False)
        self.enhanced_stack.setCurrentIndex(0)  # Show image display
        
        self.enhanced_image = Image.fromarray(enhanced_array)
        self.display_image(enhanced_array, self.enhanced_display)
        
        # Re-enable buttons
        self.enhance_btn.setEnabled(True)
        self.upload_btn.setEnabled(True)
        self.save_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        
        method = self.method_combo.currentText()
        self.statusBar().showMessage(f"Enhancement complete using {method}")
    
    def on_enhancement_error(self, error_msg):
        """Handle enhancement error"""
        # Hide loading spinner
        self.loading_spinner.stop_animation()
        self.loading_spinner.setVisible(False)
        self.loading_label.setVisible(False)
        self.enhanced_stack.setCurrentIndex(0)  # Show image display
        
        QMessageBox.critical(self, "Enhancement Error", f"Error during enhancement:\n{error_msg}")
        
        # Re-enable buttons
        self.enhance_btn.setEnabled(True)
        self.upload_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        
        self.statusBar().showMessage("Enhancement failed")
    
    def save_image(self):
        """Handle saving enhanced image"""
        if self.enhanced_image is None:
            QMessageBox.warning(self, "Warning", "No enhanced image to save!")
            return
        
        # Create output directory if it doesn't exist
        output_dir = "output"
        os.makedirs(output_dir, exist_ok=True)
        
        # Get save path
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Enhanced Image",
            os.path.join(output_dir, "enhanced_image.png"),
            "PNG Files (*.png);;JPEG Files (*.jpg *.jpeg);;All Files (*)"
        )
        
        if file_path:
            try:
                self.enhanced_image.save(file_path)
                QMessageBox.information(self, "Success", f"Enhanced image saved to:\n{file_path}")
                self.statusBar().showMessage(f"Image saved: {os.path.basename(file_path)}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to save image:\n{str(e)}")


def main():
    """Main entry point"""
    app = QApplication(sys.argv)
    
    # Set application style
    app.setStyle('Fusion')
    
    # Create and show main window
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()

