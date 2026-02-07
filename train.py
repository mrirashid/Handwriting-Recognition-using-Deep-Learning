"""
Hand Writing Recognition - Training Script
Trains a deep learning model to classify handwritten characters from page images.
"""

import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# --- CONFIGURATION ---
CONFIG = {
    "TRAIN_DIR": "./train",
    "CHAR_SIZE": (64, 64),   # Resize every character to 64x64
    "BATCH_SIZE": 64,
    "EPOCHS": 70,
    "MIN_CHAR_WIDTH": 5,     # Ignore specks of dust/noise
    "SEED": 42,
    "MODEL_NAME": "model.keras"
}

# Set Random Seeds for Reproducibility
np.random.seed(CONFIG["SEED"])
tf.random.set_seed(CONFIG["SEED"])

print("="*60)
print("Hand Writing Recognition - Training Script")
print("="*60)
print(f"TensorFlow Version: {tf.__version__}")
print(f"Training Directory: {CONFIG['TRAIN_DIR']}")
print(f"Character Size: {CONFIG['CHAR_SIZE']}")
print(f"Batch Size: {CONFIG['BATCH_SIZE']}")
print(f"Epochs: {CONFIG['EPOCHS']}")
print("="*60)


class ImageSegmentor:
    """
    Handles the breakdown of a full handwriting page into individual characters.
    Hierarchy: Page -> Lines -> Words -> Characters
    """
    
    @staticmethod
    def to_grayscale(img):
        """Convert image to grayscale."""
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


def load_dataset(data_dir):
    """
    Load and preprocess training dataset.
    Extracts class labels from filenames, segments pages into characters.
    """
    X_chars = []
    y_labels = []
    
    files = sorted([f for f in os.listdir(data_dir) if f.endswith(('.png', '.jpg'))])
    
    # Map "01" -> 0, "02" -> 1, etc.
    unique_ids = sorted(list(set([f[:2] for f in files])))
    label_map = {lab: i for i, lab in enumerate(unique_ids)}
    
    print(f"\nProcessing {len(files)} training pages...")
    print(f"Found {len(unique_ids)} unique classes: {unique_ids}")
    
    for file in tqdm(files, desc="Loading dataset"):
        path = os.path.join(data_dir, file)
        img = cv2.imread(path)
        if img is None: 
            continue
        
        # Get label from filename (first 2 characters)
        label_str = file[:2]
        if label_str not in label_map: 
            continue
        label_idx = label_map[label_str]
        
        # Vertical Split: Split page into 3 strips to handle curved text lines
        h, w = img.shape[:2]
        third = w // 3
        strips = [img[:, :third], img[:, third:2*third], img[:, 2*third:]]
        
        for strip in strips:
            lines = ImageSegmentor.extract_lines(strip)
            for line in lines:
                words = ImageSegmentor.extract_words(line)
                for word in words:
                    chars = ImageSegmentor.extract_chars(word)
                    
                    # Add to dataset
                    for char in chars:
                        X_chars.append(char)
                        y_labels.append(label_idx)
                        
    return np.array(X_chars), np.array(y_labels), label_map


def build_model(num_classes):
    """
    Build CNN model with data augmentation for character classification.
    Architecture: 4 Conv blocks + Dense head + Dropout regularization.
    """
    inp = layers.Input(shape=(CONFIG["CHAR_SIZE"][0], CONFIG["CHAR_SIZE"][1], 3))
    
    # Data Augmentation Layer (runs on GPU during training)
    x = layers.RandomRotation(0.05)(inp)
    x = layers.RandomZoom(0.05)(x)
    x = layers.RandomTranslation(0.05, 0.05)(x)
    
    # Conv Block 1
    x = layers.Conv2D(32, (3,3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    
    # Conv Block 2
    x = layers.Conv2D(64, (3,3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.2)(x)
    
    # Conv Block 3
    x = layers.Conv2D(128, (3,3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.3)(x)
    
    # Conv Block 4
    x = layers.Conv2D(256, (3,3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)  # More stable than Flatten
    
    # Dense Head
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    
    out = layers.Dense(num_classes, activation='softmax')(x)
    
    model = models.Model(inp, out)
    model.compile(
        optimizer='adam', 
        loss='sparse_categorical_crossentropy', 
        metrics=['accuracy']
    )
    return model


def main():
    """Main training pipeline."""
    
    # 1. Load and preprocess dataset
    print("\n" + "="*60)
    print("STEP 1: Loading and Preprocessing Dataset")
    print("="*60)
    
    X, y, label_map = load_dataset(CONFIG["TRAIN_DIR"])
    NUM_CLASSES = len(label_map)
    
    print(f"\nDataset Statistics:")
    print(f"  Total Characters Extracted: {len(X)}")
    print(f"  Total Classes: {NUM_CLASSES}")
    print(f"  Character Shape: {X[0].shape}")
    
    # 2. Split into train and validation sets
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    print(f"  Training Set: {len(X_train)} characters")
    print(f"  Validation Set: {len(X_val)} characters")
    
    # 3. Build model
    print("\n" + "="*60)
    print("STEP 2: Building Model")
    print("="*60)
    
    model = build_model(NUM_CLASSES)
    model.summary()
    
    # 4. Setup callbacks
    print("\n" + "="*60)
    print("STEP 3: Training Model")
    print("="*60)
    
    checkpoint = callbacks.ModelCheckpoint(
        'best_model.keras', 
        save_best_only=True, 
        monitor='val_accuracy', 
        verbose=1
    )
    
    early_stop = callbacks.EarlyStopping(
        monitor='val_accuracy', 
        patience=12, 
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor='val_loss', 
        factor=0.5, 
        patience=5, 
        min_lr=1e-7,
        verbose=1
    )
    
    # 5. Train model
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=CONFIG["EPOCHS"],
        batch_size=CONFIG["BATCH_SIZE"],
        callbacks=[checkpoint, early_stop, reduce_lr],
        verbose=1
    )
    
    # 6. Save final model
    print("\n" + "="*60)
    print("STEP 4: Saving Model")
    print("="*60)
    
    model.save(CONFIG["MODEL_NAME"])
    print(f"Model saved as: {CONFIG['MODEL_NAME']}")
    
    # 7. Save label mapping for inference
    import json
    label_map_inv = {v: k for k, v in label_map.items()}
    with open('label_map.json', 'w') as f:
        json.dump(label_map_inv, f)
    print(f"Label mapping saved as: label_map.json")
    
    # 8. Final validation accuracy
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"\nFinal Validation Accuracy: {val_acc:.2%}")
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)


if __name__ == "__main__":
    main()
