"""
Deep analysis of why bob vs family features are similar
Check if the problem is in feature extraction, not the words
"""
import numpy as np
from pathlib import Path
import cv2
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from src.preprocessor import VideoPreprocessor

print("\n" + "="*70)
print("DEEP FEATURE ANALYSIS - Bob vs Family")
print("="*70)

preprocessor = VideoPreprocessor(
    shape_predictor_path='models/shape_predictor_68_face_landmarks.dat',
    augment=False
)

english_dir = Path('data/videos/english')

# Analyze specific features that SHOULD be different
def analyze_video_details(video_path):
    """Analyze what features are actually being captured"""
    sequence = preprocessor.process_video(str(video_path))
    
    # Feature breakdown (based on 330 features)
    # Assuming features are: [landmark_coords, distances, angles, areas, velocities]
    
    return {
        'full_sequence': sequence,
        'mean': np.mean(sequence),
        'std': np.std(sequence),
        'range': np.max(sequence) - np.min(sequence),
        'temporal_variance': np.var(np.diff(sequence, axis=0)),  # How much it changes over time
    }

print("\n📊 ANALYZING 'BOB' VIDEOS:")
print("-" * 70)
bob_videos = list((english_dir / 'bob').glob('*.mp4'))[:5]
bob_analyses = []

for vid in bob_videos:
    analysis = analyze_video_details(vid)
    bob_analyses.append(analysis)
    print(f"\n{vid.name}:")
    print(f"  Mean: {analysis['mean']:.6f}")
    print(f"  Std: {analysis['std']:.6f}")
    print(f"  Range: {analysis['range']:.6f}")
    print(f"  Temporal Variance: {analysis['temporal_variance']:.6f}")

print("\n📊 ANALYZING 'FAMILY' VIDEOS:")
print("-" * 70)
family_videos = list((english_dir / 'family').glob('*.mp4'))[:5]
family_analyses = []

for vid in family_videos:
    analysis = analyze_video_details(vid)
    family_analyses.append(analysis)
    print(f"\n{vid.name}:")
    print(f"  Mean: {analysis['mean']:.6f}")
    print(f"  Std: {analysis['std']:.6f}")
    print(f"  Range: {analysis['range']:.6f}")
    print(f"  Temporal Variance: {analysis['temporal_variance']:.6f}")

# Compare temporal patterns (movement over time)
print("\n" + "="*70)
print("TEMPORAL PATTERN ANALYSIS")
print("="*70)

bob_temporal = np.mean([a['temporal_variance'] for a in bob_analyses])
family_temporal = np.mean([a['temporal_variance'] for a in family_analyses])

print(f"\nBob - Average temporal variance: {bob_temporal:.6f}")
print(f"Family - Average temporal variance: {family_temporal:.6f}")
print(f"Difference: {abs(bob_temporal - family_temporal):.6f}")

# Check if mouth opening patterns are different
print("\n" + "="*70)
print("FEATURE SPACE OVERLAP")
print("="*70)

bob_features = np.vstack([a['full_sequence'] for a in bob_analyses])
family_features = np.vstack([a['full_sequence'] for a in family_analyses])

# Calculate overlap
bob_range = (np.min(bob_features), np.max(bob_features))
family_range = (np.min(family_features), np.max(family_features))

print(f"\nBob feature range: [{bob_range[0]:.3f}, {bob_range[1]:.3f}]")
print(f"Family feature range: [{family_range[0]:.3f}, {family_range[1]:.3f}]")

# Calculate separability metrics
from scipy.spatial.distance import cdist

# Sample 100 random points from each class
bob_sample = bob_features[np.random.choice(len(bob_features), 100, replace=False)]
family_sample = family_features[np.random.choice(len(family_features), 100, replace=False)]

# Inter-class distance (should be large)
inter_class_dist = np.mean(cdist(bob_sample, family_sample, metric='euclidean'))

# Intra-class distance (should be small)
bob_intra = np.mean(cdist(bob_sample[:50], bob_sample[50:], metric='euclidean'))
family_intra = np.mean(cdist(family_sample[:50], family_sample[50:], metric='euclidean'))

print(f"\nInter-class distance (bob ↔ family): {inter_class_dist:.3f}")
print(f"Intra-class distance (bob ↔ bob): {bob_intra:.3f}")
print(f"Intra-class distance (family ↔ family): {family_intra:.3f}")

separability_ratio = inter_class_dist / ((bob_intra + family_intra) / 2)
print(f"\nSeparability ratio: {separability_ratio:.3f}")

print("\n" + "="*70)
print("DIAGNOSIS")
print("="*70)

if separability_ratio > 1.5:
    print("✅ Classes ARE separable! (ratio > 1.5)")
    print("   Problem might be with model architecture or training")
    print("\n💡 SOLUTIONS:")
    print("   1. Increase model capacity (more LSTM units)")
    print("   2. Train for MORE epochs (100+)")
    print("   3. Lower learning rate (0.0001)")
    print("   4. Use attention mechanism")
elif separability_ratio > 1.0:
    print("⚠️  Classes are MARGINALLY separable (ratio 1.0-1.5)")
    print("   Model will struggle but might learn with enough training")
    print("\n💡 SOLUTIONS:")
    print("   1. Train for MANY epochs (200+)")
    print("   2. Use attention mechanism")
    print("   3. Consider re-recording with more exaggerated movements")
else:
    print("❌ Classes are NOT separable! (ratio < 1.0)")
    print("   Features are too similar - model cannot learn")
    print("\n💡 SOLUTIONS:")
    print("   1. Re-record videos with clearer lip movements")
    print("   2. Choose different words")
    print("   3. Improve lighting/camera angle")

print("\n" + "="*70 + "\n")
