# Tomato Leaf Disease Detection System

An intelligent computer vision and machine learning application designed to diagnose tomato leaf diseases from images. This project utilizes **Uniform Local Binary Pattern (uLBP)** for texture feature extraction, **HSV** color space for color statistics, and the **K-Nearest Neighbors (KNN)** algorithm for accurate classification.

## Features
- **Automated Preprocessing Pipeline**: Includes image resizing (256x256), median filtering for noise reduction, and HSV-based segmentation to isolate the leaf from complex backgrounds.
- **Robust Feature Extraction**: Combines 59 uLBP texture features with 6 HSV color statistics to form a strong signature for each leaf.
- **High Accuracy Classification**: Achieves up to 92.5% accuracy using K-Nearest Neighbors (K=3) on the fused feature set.
- **Interactive Web Dashboard**: A Flask-based user interface that allows users to upload images and visualize every step of the AI's diagnostic process in real-time.

## Prerequisites
- Python 3.8 or higher

## Installation
1. Clone this repository to your local machine.
2. Navigate to the project directory in your terminal.
3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
### 1. Extracting Features (Training Preparation)
If you haven't generated the dataset features yet, run the main pipeline script. This will process all raw images in the `dataset/train/` folder and generate a `dataset_features.csv` file.
```bash
python main.py
```

### 2. Running the Web Application
Start the Flask development server to use the interactive dashboard:
```bash
python app.py
```
Open your web browser and navigate to **http://127.0.0.1:5000**.

## Project Structure
- `app.py`: Main Flask application and routing.
- `main.py`: Pipeline script for bulk dataset processing.
- `src/`: Core logic modules (`preprocessing.py`, `feature_extraction.py`, `classifier.py`).
- `static/`: Frontend assets, generated visual examples, and uploaded image processing steps.
- `templates/`: HTML templates for the web interface (`landing.html`, `index.html`).
- `dataset/`: Directory containing raw training and testing images.

---
*Developed for Digital Image Processing (PCD) Project - ITENAS 2026*
