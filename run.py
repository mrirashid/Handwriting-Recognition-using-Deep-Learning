"""
Hand Writing Recognition - Deployment Script (run.py)
Loads trained model and evaluates on test images.
Runs on Windows CPU without GPU.
"""

import os
import cv2
import numpy as np
import tensorflow as tf
import json
import csv
from tqdm import tqdm

# Force CPU usage (disable GPU)
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
tf.config.set_visible_devices([], 'GPU')

# --- CONFIGURATION ---
CONFIG = {
    "TEST_DIR": "./test",
    "MODEL_PATH": "model.keras",
    "LABEL_MAP_PATH": "label_map.json",
    "OUTPUT_CSV": "result.csv",
    "CHAR_SIZE": (64, 64),
    "MIN_CHAR_WIDTH": 5,
}

print("="*60)
print("Hand Writing Recognition - Deployment Script")
print("="*60)
print(f"TensorFlow Version: {tf.__version__}")
print(f"Test Directory: {CONFIG['TEST_DIR']}")
print(f"Model Path: {CONFIG['MODEL_PATH']}")
print(f"Output CSV: {CONFIG['OUTPUT_CSV']}")
print("="*60)


class ImageSegmentor:
    """
    Handles the breakdown of a full handwriting page into individual characters.
    Hierarchy: Page -> Lines -> Words -> Characters
    """
    
    @staticmethod
    def to_grayscale(img):
        """Convert image to grayscale if needed."""
        if len(img.shape) == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img

    @staticmethod
    def extract_lines(img):
        """Step 1: Find text lines using Horizontal Projection."""
        gray = ImageSegmentor.to_grayscale(img)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Morphological closing to fuse letters into solid blocks for line detection
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1)) 
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        proj = np.sum(closed, axis=1)
        height = proj.shape[0]
        th_val = np.max(proj) * 0.05
        
        lines = []
        in_line = False
        start = 0
        
        for y, val in enumerate(proj):
            if val > th_val and not in_line:
                in_line = True
                start = max(0, y - 6)  # Add buffer
            elif val <= th_val and in_line:
                in_line = False
                end = min(height, y + 6)
                if (end - start) > 10: 
                    lines.append(img[start:end, :])
        
        # Fallback if no lines found
        if not lines:
            return [img]
            
        return lines

    @staticmethod
    def extract_words(line_img):
        """Step 2: Find words in a line using Dilated Contours."""
        gray = ImageSegmentor.to_grayscale(line_img)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Dilate horizontally to connect letters
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (8, 1))
        dilated = cv2.dilate(thresh, kernel, iterations=1)
        
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        words = []
        boundingBoxes = [cv2.boundingRect(c) for c in contours]
        # Sort left-to-right
        if boundingBoxes:
            (contours, boundingBoxes) = zip(*sorted(zip(contours, boundingBoxes), key=lambda b: b[1][0]))
        
            for x, y, w, h in boundingBoxes:
                if w > 5 and h > 8:
                    words.append(line_img[y:y+h, x:x+w])
        return words

    @staticmethod
    def extract_chars(word_img):
        """Step 3: Find characters using Vertical Projection."""
        gray = ImageSegmentor.to_grayscale(word_img)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        proj = np.sum(thresh, axis=0)
        th_val = np.max(proj) * 0.05
        
        chars = []
        in_char = False
        start = 0
        w_img = word_img.shape[1]
        
        for x, val in enumerate(proj):
            if val > th_val and not in_char:
                in_char = True
                start = max(0, x - 1)
            elif val <= th_val and in_char:
                in_char = False
                end = min(w_img, x + 1)
                if (end - start) >= CONFIG["MIN_CHAR_WIDTH"]:
                    char_roi = word_img[:, start:end]
                    chars.append(ImageSegmentor.normalize_char(char_roi))
                    
        return chars

    @staticmethod
    def normalize_char(char_img):
        """Step 4: Resize character to fixed square size with padding."""
        h, w = char_img.shape[:2]
        target_h, target_w = CONFIG["CHAR_SIZE"]
        
        scale = min(target_w/w, target_h/h)
        nw, nh = int(w * scale), int(h * scale)
        nw, nh = max(1, nw), max(1, nh)
        
        resized = cv2.resize(char_img, (nw, nh))
        
        # Create blank canvas (white background)
        norm_img = np.ones((target_h, target_w, 3), dtype=np.uint8) * 255
        
        # Center the character
        y_off = (target_h - nh) // 2
        x_off = (target_w - nw) // 2
        
        if len(resized.shape) == 2:
            resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
            
        norm_img[y_off:y_off+nh, x_off:x_off+nw] = resized
        return norm_img.astype('float32') / 255.0


def extract_page_characters(img):
    """
    Extract all characters from a test page image.
    Uses vertical strip splitting to handle curved text lines.
    """
    page_chars = []
    
    # Vertical splits: Split page into 3 strips
    h, w = img.shape[:2]
    third = w // 3
    strips = [img[:, :third], img[:, third:2*third], img[:, 2*third:]]
    
    for strip in strips:
        lines = ImageSegmentor.extract_lines(strip)
        for line in lines:
            words = ImageSegmentor.extract_words(line)
            for word in words:
                chars = ImageSegmentor.extract_chars(word)
                page_chars.extend(chars)
    
    return page_chars


def predict_page_label(model, page_chars, inv_label_map):
    """
    Predict the class label for a page using soft voting.
    Sums probabilities across all characters and returns the most likely class.
    """
    if len(page_chars) == 0:
        return "Unknown"
    
    # Batch predict on all characters
    X_test_page = np.array(page_chars)
    preds = model.predict(X_test_page, verbose=0)
    
    # Soft Voting: Sum probabilities across all characters
    summed_probs = np.sum(preds, axis=0)
    final_idx = np.argmax(summed_probs)
    
    # Convert index back to label string (e.g., 0 -> "01")
    pred_label = inv_label_map.get(str(final_idx), "Unknown")
    
    return pred_label


def main():
    """Main deployment pipeline."""
    
    # 1. Load trained model
    print("\n" + "="*60)
    print("STEP 1: Loading Trained Model")
    print("="*60)
    
    if not os.path.exists(CONFIG["MODEL_PATH"]):
        print(f"ERROR: Model file '{CONFIG['MODEL_PATH']}' not found!")
        print("Please run train.py first to generate the model.")
        return
    
    model = tf.keras.models.load_model(CONFIG["MODEL_PATH"])
    print(f"Model loaded successfully from: {CONFIG['MODEL_PATH']}")
    
    # 2. Load label mapping
    if os.path.exists(CONFIG["LABEL_MAP_PATH"]):
        with open(CONFIG["LABEL_MAP_PATH"], 'r') as f:
            inv_label_map = json.load(f)
        print(f"Label mapping loaded from: {CONFIG['LABEL_MAP_PATH']}")
    else:
        print(f"WARNING: Label mapping file '{CONFIG['LABEL_MAP_PATH']}' not found!")
        print("Using default mapping (index as string).")
        # Fallback: Create a simple mapping
        num_classes = model.output_shape[-1]
        inv_label_map = {str(i): f"{i+1:02d}" for i in range(num_classes)}
    
    # 3. Get test files
    print("\n" + "="*60)
    print("STEP 2: Processing Test Images")
    print("="*60)
    
    if not os.path.exists(CONFIG["TEST_DIR"]):
        print(f"ERROR: Test directory '{CONFIG['TEST_DIR']}' not found!")
        return
    
    test_files = sorted([f for f in os.listdir(CONFIG["TEST_DIR"]) 
                        if f.endswith(('.png', '.jpg', '.jpeg'))])
    
    if len(test_files) == 0:
        print(f"ERROR: No test images found in '{CONFIG['TEST_DIR']}'!")
        return
    
    print(f"Found {len(test_files)} test images")
    
    # 4. Process each test image
    correct = 0
    total = 0
    csv_results = []
    
    print("\nProcessing test images...")
    for file in tqdm(test_files, desc="Evaluating"):
        # Extract true label from filename (first 2 characters)
        try:
            true_label = file[:2]
        except:
            print(f"WARNING: Could not extract label from filename: {file}")
            continue
        
        # Load image
        path = os.path.join(CONFIG["TEST_DIR"], file)
        img = cv2.imread(path)
        if img is None:
            print(f"WARNING: Could not read image: {file}")
            continue
        
        # Extract characters from page
        page_chars = extract_page_characters(img)
        
        # Predict label
        pred_label = predict_page_label(model, page_chars, inv_label_map)
        
        # Check accuracy
        if pred_label == true_label:
            correct += 1
        total += 1
        
        # Store result for CSV
        csv_results.append([file, true_label, pred_label])
    
    # 5. Calculate and display average accuracy
    print("\n" + "="*60)
    print("STEP 3: Results")
    print("="*60)
    
    if total > 0:
        accuracy = correct / total
        print(f"\nAverage Accuracy: {accuracy:.2%}")
        print(f"Correct: {correct}/{total}")
    else:
        print("No test images were processed!")
        return
    
    # 6. Save results to CSV
    print("\n" + "="*60)
    print("STEP 4: Saving Results")
    print("="*60)
    
    with open(CONFIG["OUTPUT_CSV"], mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["Filename", "Actual_Label", "Predicted_Label"])
        writer.writerows(csv_results)
    
    print(f"Results saved to: {CONFIG['OUTPUT_CSV']}")
    
    # 7. Display sample results
    print("\nSample Results (first 10):")
    print("-" * 60)
    print(f"{'Filename':<25} {'Actual':<10} {'Predicted':<10} {'Match'}")
    print("-" * 60)
    for i, (filename, actual, predicted) in enumerate(csv_results[:10]):
        match = "✓" if actual == predicted else "✗"
        print(f"{filename:<25} {actual:<10} {predicted:<10} {match}")
    
    print("\n" + "="*60)
    print("Evaluation Complete!")
    print("="*60)


if __name__ == "__main__":
    main()
