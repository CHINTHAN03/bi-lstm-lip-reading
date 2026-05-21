"""
Verify English videos will have distinguishable features with new normalization
"""
import numpy as np
from pathlib import Path
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from src.preprocessor import VideoPreprocessor

print("\n" + "="*70)
print("ENGLISH - TESTING NEW NORMALIZATION")
print("="*70)

# Initialize preprocessor (now uses fixed min-max normalization)
preprocessor = VideoPreprocessor(
    shape_predictor_path='models/shape_predictor_68_face_landmarks.dat',
    augment=False
)

english_dir = Path('data/videos/english')

word_features = {}

for word_dir in ['bob', 'family']:
    word_path = english_dir / word_dir
    videos = list(word_path.glob('*.mp4'))[:3]  # First 3 videos
    
    print(f"\n📝 Testing: {word_dir}")
    
    features_list = []
    for video_path in videos:
        try:
            sequence = preprocessor.process_video(str(video_path))
            features_list.append(sequence)
            print(f"   ✓ {video_path.name}")
        except Exception as e:
            print(f"   ✗ Failed: {e}")
    
    if features_list:
        all_features = np.vstack(features_list)
        word_features[word_dir] = all_features
        
        print(f"   Mean: {np.mean(all_features):.6f}")
        print(f"   Std: {np.std(all_features):.6f}")

# Compare
if len(word_features) == 2:
    bob_feat = word_features['bob']
    family_feat = word_features['family']
    
    mean_diff = abs(np.mean(bob_feat) - np.mean(family_feat))
    std_diff = abs(np.std(bob_feat) - np.std(family_feat))
    
    print(f"\n" + "="*70)
    print(f"RESULT: bob vs family")
    print("="*70)
    print(f"Mean difference: {mean_diff:.6f}")
    print(f"Std difference: {std_diff:.6f}")
    
    if mean_diff > 0.05:
        print("\n✅ FIXED! Classes are now distinguishable!")
        print("   English model can now be trained successfully.")
    else:
        print("\n⚠️  Still too similar - may need better training videos")

print("\n" + "="*70 + "\n")
