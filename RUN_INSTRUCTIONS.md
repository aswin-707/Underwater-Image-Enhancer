# How to Run the Application

## Step 1: Open Terminal/Command Prompt

- **Windows**: Press `Win + R`, type `cmd` or `powershell`, press Enter
- Or right-click in the project folder and select "Open in Terminal"

## Step 2: Navigate to Project Directory

```bash
cd C:\Users\aswin\Projects
```

## Step 3: Verify You're in the Right Location

You should see these files:
- `main.py`
- `gui_app.py`
- `requirements.txt`
- `models/` folder
- `utils/` folder

## Step 4: Install Dependencies (First Time Only)

```bash
pip install -r requirements.txt
```

## Step 5: Run the Application

```bash
python main.py
```

Or alternatively:

```bash
python gui_app.py
```

## Expected Result

A GUI window should open with the title:
**"AI-Based Underwater Image Enhancement System for Increased Maritime Security"**

## Troubleshooting

### If you get "python is not recognized"
- Try: `python3 main.py`
- Or: `py main.py`

### If you get "No module named 'PyQt5'"
- Run: `pip install PyQt5`

### If you're in the wrong directory
- Check current directory: `cd` (PowerShell) or `cd` (CMD)
- Navigate to project: `cd C:\Users\aswin\Projects`

## Quick Test

To verify everything works:
1. Run `python main.py`
2. Click "Upload Image"
3. Select any image file
4. Choose "Fusion-based Enhancement"
5. Click "Enhance Image"
6. You should see the enhanced result!

