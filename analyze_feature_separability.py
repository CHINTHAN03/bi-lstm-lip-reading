"""
Analyze if the two words actually have different lip features BEFORE normalization
"""
import numpy as np
from pathlib import Path
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from src.preprocessor import VideoPreprocessor

print("\n" + "="*70)
print("FEATURE ANALYSIS - BEFORE & AFTER NORMALIZATION")
print("="*70)

# Initialize preprocessor WITHOUT augmentation
preprocessor = VideoPreprocessor(
    shape_predictor_path='models/shape_predictor_68_face_landmarks.dat',
    augment=False
)

kannada_dir = Path('data/videos/kannada')
word_folders = [d for d in kannada_dir.iterdir() if d.is_dir()]

word_features = {}

for word_dir in sorted(word_folders):
    word = word_dir.name
    videos = list(word_dir.glob('*.mp4'))[:3]  # Check first 3 videos
    
    print(f"\n📝 Analyzing: {word}")
    
    features_list = []
    for video_path in videos:
        try:
            # Process video
            sequence = preprocessor.process_video(str(video_path))
            features_list.append(sequence)
            print(f"   {video_path.name}: shape={sequence.shape}")
        except Exception as e:
            print(f"   ✗ Failed: {e}")
    
    if features_list:
        # Stack all features
        all_features = np.vstack(features_list)
        word_features[word] = all_features
        
        print(f"\n   Combined shape: {all_features.shape}")
        print(f"   Mean: {np.mean(all_features):.6f}")
        print(f"   Std: {np.std(all_features):.6f}")
        print(f"   Min: {np.min(all_features):.6f}")
        print(f"   Max: {np.max(all_features):.6f}")

# Compare the two words
if len(word_features) == 2:
    words = list(word_features.keys())
    feat1 = word_features[words[0]]
    feat2 = word_features[words[1]]
    
    print(f"\n" + "="*70)
    print(f"COMPARISON: {words[0]} vs {words[1]}")
    print("="*70)
    
    mean_diff = abs(np.mean(feat1) - np.mean(feat2))
    std_diff = abs(np.std(feat1) - np.std(feat2))
    
    print(f"Mean difference: {mean_diff:.6f}")
    print(f"Std difference: {std_diff:.6f}")
    
    # Statistical test
    correlation = np.corrcoef(feat1.flatten()[:1000], feat2.flatten()[:1000])[0,1]
    print(f"Correlation: {correlation:.4f}")
    
    print(f"\n📊 VERDICT:")
    if mean_diff < 0.01 and std_diff < 0.01:
        print("   ⚠️  IDENTICAL DISTRIBUTIONS - Model cannot learn!")
        print("   Problem: Features are too similar after normalization")
        print("\n   🔧 SOLUTIONS:")
        print("   1. Re-record with MORE EXAGGERATED lip movements")
        print("   2. Choose words with more distinct phonetics")
        print("   3. Ensure camera angle captures lips clearly")
    elif correlation > 0.8:
        print("   ⚠️  HIGH CORRELATION - May be difficult to learn")
        print("   Consider choosing words with more distinct movements")
    else:
        print("   ✓ Features are distinguishable!")
        print("   Model should be able to learn with proper training")

print("\n" + "="*70 + "\n")
