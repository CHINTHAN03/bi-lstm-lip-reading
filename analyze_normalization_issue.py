"""
Analyze the critical normalization issue

The problem: Per-video min-max normalization destroys inter-class differences!

Example:
- Video A (bob): features range [0.1, 0.3] -> normalized to [-1, 1]
- Video B (family): features range [0.15, 0.35] -> normalized to [-1, 1]

After normalization, both videos have the SAME range [-1, 1], 
so the model can't learn the difference between "bob" and "family"!

Solution: Global normalization across all training videos
"""

import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

print("="*60)
print("CRITICAL NORMALIZATION ISSUE ANALYSIS")
print("="*60)

print("\n📊 PROBLEM DEMONSTRATION:")
print("-"*60)

# Simulate two different words with different feature ranges
bob_features = np.random.uniform(0.1, 0.3, (75, 330))
family_features = np.random.uniform(0.15, 0.35, (75, 330))

print(f"\nOriginal Features (before normalization):")
print(f"  'bob'    - Mean: {bob_features.mean():.4f}, Range: [{bob_features.min():.4f}, {bob_features.max():.4f}]")
print(f"  'family' - Mean: {family_features.mean():.4f}, Range: [{family_features.min():.4f}, {family_features.max():.4f}]")
print(f"  Difference: {abs(bob_features.mean() - family_features.mean()):.4f}")

# Per-video normalization (CURRENT APPROACH - WRONG!)
def normalize_per_video(sequence):
    min_val = np.min(sequence)
    max_val = np.max(sequence)
    return 2 * (sequence - min_val) / (max_val - min_val) - 1

bob_normalized = normalize_per_video(bob_features)
family_normalized = normalize_per_video(family_features)

print(f"\nPer-Video Normalized (CURRENT - WRONG!):")
print(f"  'bob'    - Mean: {bob_normalized.mean():.4f}, Range: [{bob_normalized.min():.4f}, {bob_normalized.max():.4f}]")
print(f"  'family' - Mean: {family_normalized.mean():.4f}, Range: [{family_normalized.min():.4f}, {family_normalized.max():.4f}]")
print(f"  Difference: {abs(bob_normalized.mean() - family_normalized.mean()):.4f}")
print(f"  ❌ BOTH HAVE IDENTICAL RANGE [-1, 1] - NO DISCRIMINATIVE POWER!")

# Global normalization (CORRECT APPROACH)
def normalize_global(sequences_list):
    all_data = np.concatenate(sequences_list)
    min_val = np.min(all_data)
    max_val = np.max(all_data)
    return [2 * (seq - min_val) / (max_val - min_val) - 1 for seq in sequences_list]

bob_global, family_global = normalize_global([bob_features, family_features])

print(f"\nGlobal Normalized (CORRECT!):")
print(f"  'bob'    - Mean: {bob_global.mean():.4f}, Range: [{bob_global.min():.4f}, {bob_global.max():.4f}]")
print(f"  'family' - Mean: {family_global.mean():.4f}, Range: [{family_global.min():.4f}, {family_global.max():.4f}]")
print(f"  Difference: {abs(bob_global.mean() - family_global.mean()):.4f}")
print(f"  ✅ PRESERVES CLASS DIFFERENCES!")

print("\n" + "="*60)
print("SOLUTION")
print("="*60)
print("""
1. Compute global statistics during preprocessing:
   - Calculate min/max across ALL training videos
   - Save these statistics

2. Apply global normalization:
   - Use same min/max for all videos (train, val, test)
   - Preserves absolute feature values

3. Implementation:
   - Add compute_global_stats() method
   - Save stats to file (e.g., 'normalization_stats.npz')
   - Load and apply during training/prediction
""")

print("\n" + "="*60)
print("WHY 50% ACCURACY?")
print("="*60)
print("""
With per-video normalization:
- ALL videos look identical after normalization
- Model learns random patterns (noise)
- Validation accuracy stuck at chance level (50% for 2 classes)
- No matter how good the features are, normalization destroys them!

The enhanced detection improvements (smoothing, velocity, openness)
ARE working, but the normalization is throwing away the improvements!
""")
