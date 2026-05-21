"""
Diagnostic tool to compare live lip features vs training features
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import numpy as np
from pathlib import Path
import cv2
from src.preprocessor import VideoPreprocessor
import matplotlib.pyplot as plt

print("="*60)
print("LIP TRACKING QUALITY DIAGNOSTIC")
print("="*60)

# Initialize preprocessor
preprocessor = VideoPreprocessor(
    shape_predictor_path='./models/shape_predictor_68_face_landmarks.dat',
    sequence_length=75,
    target_size=(100, 100),
    augment=False
)

# Load global normalization stats
try:
    preprocessor.load_global_normalization_stats()
    print("✓ Loaded global normalization stats")
except:
    print("✗ No global normalization stats found")

# Test on a few training videos
print("\n" + "="*60)
print("ANALYZING TRAINING VIDEOS:")
print("="*60)

for word in ['bob', 'family']:
    print(f"\n{word.upper()} videos:")
    video_dir = Path(f'./data/videos/english/{word}')
    video_files = list(video_dir.glob('*.mp4'))[:3]
    
    for video_file in video_files:
        print(f"\n  {video_file.name}:")
        
        cap = cv2.VideoCapture(str(video_file))
        frame_count = 0
        lip_detected_count = 0
        features_list = []
        
        while cap.isOpened() and frame_count < 100:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Try to detect lips
            try:
                results = preprocessor.face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                
                if results.multi_face_landmarks:
                    lip_detected_count += 1
                    
                    # Get lip landmarks
                    landmarks = results.multi_face_landmarks[0]
                    h, w = frame.shape[:2]
                    
                    # Extract lip points
                    outer_lip_indices = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 146, 91, 181, 84, 17, 314, 405, 321, 375]
                    inner_lip_indices = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
                    
                    outer_lip_points = np.array([[landmarks.landmark[i].x * w, landmarks.landmark[i].y * h] 
                                                for i in outer_lip_indices])
                    inner_lip_points = np.array([[landmarks.landmark[i].x * w, landmarks.landmark[i].y * h] 
                                                for i in inner_lip_indices])
                    
                    # Normalize
                    center = np.mean(outer_lip_points, axis=0)
                    outer_norm = outer_lip_points - center
                    inner_norm = inner_lip_points - center
                    
                    # Compute features
                    features = preprocessor._compute_geometric_features(outer_norm, inner_norm)
                    features_list.append(features)
            
            except Exception as e:
                pass
        
        cap.release()
        
        detection_rate = (lip_detected_count / frame_count * 100) if frame_count > 0 else 0
        
        if len(features_list) > 0:
            features_array = np.array(features_list)
            mean_magnitude = np.mean(np.linalg.norm(features_array, axis=1))
            std_magnitude = np.std(np.linalg.norm(features_array, axis=1))
            
            print(f"    Frames: {frame_count}, Lips detected: {lip_detected_count} ({detection_rate:.1f}%)")
            print(f"    Features extracted: {len(features_list)}")
            print(f"    Feature magnitude: {mean_magnitude:.2f} ± {std_magnitude:.2f}")
            print(f"    Feature shape: {features_array.shape}")
        else:
            print(f"    ✗ NO LIPS DETECTED in any frame!")

# Compare with preprocessed training data
print("\n" + "="*60)
print("COMPARING WITH PREPROCESSED TRAINING DATA:")
print("="*60)

for word in ['bob', 'family']:
    print(f"\n{word.upper()} preprocessed:")
    preprocessed_files = list(Path(f'./data/preprocessed/english').glob(f'{word}*.npy'))[:5]
    
    magnitudes = []
    for pfile in preprocessed_files:
        features = np.load(pfile)
        magnitude = np.mean(np.linalg.norm(features, axis=1))
        magnitudes.append(magnitude)
    
    if magnitudes:
        print(f"  Average feature magnitude: {np.mean(magnitudes):.2f} ± {np.std(magnitudes):.2f}")
        print(f"  Min: {np.min(magnitudes):.2f}, Max: {np.max(magnitudes):.2f}")

print("\n" + "="*60)
print("RECOMMENDATION:")
print("="*60)
print("""
If live detection rate is < 80%:
  → Improve lighting, face camera directly, reduce motion

If feature magnitudes differ significantly:
  → Check normalization stats are loaded
  → Verify same preprocessing in live vs training

If movement is always 100%:
  → Temporal smoothing might be too aggressive
  → Check if features are changing appropriately
""")
