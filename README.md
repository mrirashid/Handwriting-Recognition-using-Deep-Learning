# Handwriting Recognition using Deep Learning

A deep learning-based system for recognizing handwritten characters from scanned page images. The project uses a Convolutional Neural Network (CNN) to classify individual characters extracted through image segmentation techniques.

---

## Table of Contents

1. [Overview](#overview)
2. [Features](#features)
3. [Project Structure](#project-structure)
4. [Requirements](#requirements)
5. [Installation](#installation)
6. [Usage](#usage)
7. [Model Architecture](#model-architecture)
8. [How It Works](#how-it-works)
9. [Configuration](#configuration)

---

## Overview

This project provides a complete pipeline for handwritten character recognition:

- Accepts full-page scanned images of handwritten text
- Automatically segments pages into lines, words, and individual characters
- Classifies each character using a trained CNN model
- Outputs predictions to a CSV file

The system supports 70 character classes and is designed to work with CPU inference for deployment flexibility.

---

## Features

- Automatic page segmentation using horizontal and vertical projections
- Multi-level extraction: Page to Lines to Words to Characters
- CNN-based character classification with data augmentation
- Batch processing of multiple test images
- CPU-optimized inference for deployment
- Reproducible training with fixed random seeds

---

## Project Structure

```
Hand Writing Recognition/
    train.py            # Training script for the CNN model
    run.py              # Inference script for testing
    model.keras         # Trained model weights
    label_map.json      # Mapping of class indices to labels
    requirements.txt    # Python dependencies
    result.csv          # Output predictions
    train/              # Training images (labeled by filename prefix)
    test/               # Test images for inference
```

---

## Requirements

- Python 3.8 or higher
- TensorFlow
- OpenCV
- NumPy
- scikit-learn
- tqdm
- matplotlib
- seaborn

---

## Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/yourusername/handwriting-recognition.git
   cd handwriting-recognition
   ```

2. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

### Training the Model

To train the model on your dataset, place labeled images in the `train/` directory. Image filenames should start with a two-digit class identifier (e.g., `01_sample.png`, `02_example.jpg`).

Run the training script:

```bash
python train.py
```

Training parameters:

- Epochs: 70
- Batch size: 64
- Character size: 64x64 pixels

The trained model will be saved as `model.keras` and the label mapping as `label_map.json`.

### Running Inference

Place test images in the `test/` directory and run:

```bash
python run.py
```

The script will:

- Load the trained model
- Process each image in the test directory
- Segment characters from the pages
- Predict character classes
- Save results to `result.csv`

---

## Model Architecture

The CNN model consists of the following layers:

| Layer Type        | Details                                             |
| ----------------- | --------------------------------------------------- |
| Input             | 64 x 64 x 3 (RGB image)                             |
| Data Augmentation | Rotation, Zoom, Translation                         |
| Conv Block 1      | 32 filters, 3x3, BatchNorm, MaxPool                 |
| Conv Block 2      | 64 filters, 3x3, BatchNorm, MaxPool, Dropout (0.2)  |
| Conv Block 3      | 128 filters, 3x3, BatchNorm, MaxPool, Dropout (0.3) |
| Conv Block 4      | 256 filters, 3x3, BatchNorm, GlobalAvgPool          |
| Dense             | 512 units, ReLU, Dropout (0.4)                      |
| Output            | Softmax (70 classes)                                |

---

## How It Works

### Image Segmentation Pipeline

1. **Line Extraction**: Uses horizontal projection to identify text lines by analyzing pixel density across rows.

2. **Word Extraction**: Applies morphological dilation and contour detection to isolate individual words within each line.

3. **Character Extraction**: Uses vertical projection to segment characters within words based on gaps in pixel density.

4. **Normalization**: Each character is resized to 64x64 pixels with aspect ratio preservation and centered on a white background.

### Training Process

- Images are loaded from the `train/` directory
- Class labels are extracted from the first two characters of each filename
- Pages are split into vertical strips to handle curved text
- Characters are segmented and labeled
- The model is trained with data augmentation for robustness
- Validation split is used for monitoring generalization

### Inference Process

- Test images are processed through the same segmentation pipeline
- The trained model predicts the class for each extracted character
- Results are compiled and saved to CSV

---

## Configuration

Key parameters can be modified in the configuration dictionaries within `train.py` and `run.py`:

| Parameter      | Default  | Description                        |
| -------------- | -------- | ---------------------------------- |
| CHAR_SIZE      | (64, 64) | Target size for character images   |
| BATCH_SIZE     | 64       | Training batch size                |
| EPOCHS         | 70       | Number of training epochs          |
| MIN_CHAR_WIDTH | 5        | Minimum width to consider as valid |
| SEED           | 42       | Random seed for reproducibility    |

---

## License

This project is provided for educational and research purposes.
# Handwriting-Recognition-using-Deep-Learning
