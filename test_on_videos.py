"""
Test model on actual recorded videos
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

# Load model
print("Loading model...")
model = tf.keras.models.load_model(
    './models/best_model_english.h5',
    custom_objects={'AttentionLayer': AttentionLayer}
)

# Load class mapping
with open('./models/class_mapping_english.json', 'r') as f:
    class_mapping = json.load(f)
idx_to_label = class_mapping['idx_to_label']

# Initialize preprocessor (same as training)
preprocessor = VideoPreprocessor(
    shape_predictor_path='./models/shape_predictor_68_face_landmarks.dat',
    sequence_length=75,
    target_size=(100, 100),
    augment=False
)
preprocessor.load_global_normalization_stats()

print("\n" + "="*60)
print("TESTING MODEL ON ACTUAL RECORDED VIDEOS")
print("="*60)

for word in ['bob', 'family']:
    print(f"\n{word.upper()} videos:")
    video_dir = Path(f'./data/videos/english/{word}')
    video_files = list(video_dir.glob('*.mp4'))[:5]
    
    correct = 0
    for video_file in video_files:
        # Process video (same as training preprocessing)
        sequence = preprocessor.process_video(str(video_file))
        
        if sequence is not None:
            # Predict
            pred = model.predict(np.expand_dims(sequence, 0), verbose=0)
            pred_class = np.argmax(pred)
            pred_label = idx_to_label[str(pred_class)]
            confidence = np.max(pred)
            
            is_correct = word in pred_label.lower()
            if is_correct:
                correct += 1
            
            status = "✓" if is_correct else "✗"
            print(f"  {status} {video_file.name[:35]:35s} -> {pred_label:20s} ({confidence:.1%})")
    
    print(f"\n  Accuracy: {correct}/{len(video_files)} = {correct/len(video_files)*100:.1%}")

print("\n" + "="*60)
print("If videos predict correctly but live doesn't:")
print("  → Live preprocessing differs from video preprocessing")
print("  → Check normalization, temporal features, smoothing")
print("="*60)
