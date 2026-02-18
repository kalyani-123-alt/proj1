# DeepFake Detector GUI - User Guide

## Quick Start

### Launch the GUI Application

**Option 1: Direct Launch**
```bash
python launch_gui.py
```

**Option 2: From Main Menu**
```bash
python detect_deepfake.py --interactive
```
Then select option **5** (Launch GUI)

**Option 3: Command Line**
```bash
python detect_deepfake.py --gui
```

## Features

### 1. **Toggle Icons for Media Type**
- 🖼️ **Image** - Select this for analyzing single images
- 🎬 **Video** - Select this for analyzing video files

### 2. **Model Loading**
1. Click "Browse" to select your trained model checkpoint (`.chkpt` file)
2. Click "Load Model" to load it into memory
3. Wait for the "Model loaded successfully!" message

### 3. **Media Analysis**
1. Select your media type (Image or Video) using the toggle buttons
2. Click "Select File" to choose an image or video file
3. Click "Analyze" to process the media

### 4. **Results Display**

**Left Panel - Detection Results:**
- Overall fake/real confidence percentages
- Per-frame analysis showing:
  - Frame number
  - Fake confidence percentage
  - Real confidence percentage

**Right Panel - Visualization:**
- Original image/frame with heatmap overlay
- **Red/Yellow regions** = Areas the model identifies as suspicious (likely fake)
- **Blue regions** = Areas the model considers normal (likely real)
- For videos: Use the slider to navigate between frames

### 5. **Frame Navigation (Videos Only)**
- Use the horizontal slider to move between frames
- Frame counter shows current frame (e.g., "5/15")
- Each frame shows its individual fake/real confidence

## Supported Formats

**Images:**
- `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tiff`, `.tif`, `.webp`

**Videos:**
- `.mp4`, `.mov`, `.avi`, `.mkv`, `.mpg`, `.mpeg`, `.wmv`

## Understanding the Visualization

The **Grad-CAM heatmap** highlights which parts of the image/frame the model focuses on when making its fake/real prediction:

- **Hot colors (Red/Yellow)**: Regions that strongly indicate the content is FAKE
- **Cool colors (Blue)**: Regions that indicate the content is REAL
- The overlay is semi-transparent so you can still see the original image

## Tips

1. **For best results**: Use a trained model checkpoint from your training session
2. **Video analysis**: The GUI samples frames from the video for analysis
3. **Large files**: Processing may take a moment - watch the status bar for progress
4. **Model compatibility**: Works with all model architectures (Model_1 through Model_6)

## Troubleshooting

**"Please load a model first"**
- Make sure you've loaded a model checkpoint before analyzing

**"No frames could be extracted"**
- Check that your video file is not corrupted
- Try a different video format

**GUI doesn't open**
- Ensure tkinter is installed: `python -m tkinter` (should open a test window)
- On some Linux systems, you may need: `sudo apt-get install python3-tk`

## Example Workflow

1. Launch GUI: `python launch_gui.py`
2. Load model: Browse → Select `logs/.../highest_acc/DeepFakeDetectModel_5.chkpt` → Load Model
3. Select media type: Click 🎬 Video (or 🖼️ Image)
4. Select file: Click "Select File" → Choose your video/image
5. Analyze: Click "Analyze" → Wait for results
6. Review: Check the results panel and visualization panel
7. Navigate: For videos, use the slider to see different frames

