"""
Main entry point for AI-Based Underwater Image Enhancement System
Run this file to launch the GUI application
"""

import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if __name__ == '__main__':
    from gui_app import main
    main()

