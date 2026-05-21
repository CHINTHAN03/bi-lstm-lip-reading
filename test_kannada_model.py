"""
Test Kannada model on actual videos
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import numpy as np
from pathlib import Path
import tensorflow as tf
from src.model import AttentionLayer
from src.preprocessor import VideoPreprocessor
import json

# Load Kannada model
print("Loading Kannada model...")
model = tf.keras.models.load_model(
    './models/best_model_kannada.h5',
    custom_objects={'AttentionLayer': AttentionLayer}
)

# Load class mapping
with open('./models/class_mapping_kannada.json', 'r', encoding='utf-8') as f:
    class_mapping = json.load(f)

idx_to_label = {int(k): v for k, v in class_mapping['idx_to_label'].items()}
print(f"Classes: {list(class_mapping['label_to_idx'].keys())}")

# Initialize preprocessor
preprocessor = VideoPreprocessor(
    shape_predictor_path='./models/shape_predictor_68_face_landmarks.dat',
    sequence_length=75,
    target_size=(100, 100),
    augment=False
)

# Check if global normalization stats exist for Kannada
try:
    preprocessor.load_global_normalization_stats()
    print("✓ Loaded global normalization stats")
except:
    print("✗ No global normalization stats - will normalize per-sequence")

print("\n" + "="*60)
print("TESTING KANNADA MODEL ON VIDEOS")
print("="*60)

# Get Kannada video directories (Unicode names)
kannada_dir = Path('./data/videos/kannada')
word_dirs = [d for d in kannada_dir.iterdir() if d.is_dir()]

for word_dir in word_dirs:
    word = word_dir.name
    print(f"\n{word} videos:")
    
    video_files = list(word_dir.glob('*.mp4'))[:5]
    correct = 0
    
    for video_file in video_files:
        # Process video
        sequence = preprocessor.process_video(str(video_file))
        
        if sequence is not None:
            # Predict
            pred = model.predict(np.expand_dims(sequence, 0), verbose=0)
            pred_class = np.argmax(pred)
            pred_label = idx_to_label[pred_class]
            confidence = np.max(pred)
            
            # Check if prediction matches (word is in the label)
            is_correct = word in pred_label
            if is_correct:
                correct += 1
            
            status = "✓" if is_correct else "✗"
            print(f"  {status} {video_file.name[:40]:40s} -> {pred_label:30s} ({confidence:.1%})")
    
    accuracy = (correct / len(video_files) * 100) if video_files else 0
    print(f"\n  Accuracy: {correct}/{len(video_files)} = {accuracy:.1%}")

print("\n" + "="*60)
print("DIAGNOSIS:")
print("="*60)
print("If accuracy is low:")
print("  1. Words might have similar lip movements")
print("  2. Model needs retraining with variance-robust augmentation")
print("  3. Need to preprocess Kannada videos first")
print("  4. Global normalization stats might be missing")
