"""
Deep Analysis: Why is the model struggling with bob vs family?

These words ARE different:
- bob: /b/ /ɑ/ /b/ - bilabial, open back vowel, bilabial
- family: /f/ /æ/ /m/ /ə/ /l/ /i/ - labiodental, front vowel, bilabial, schwa, lateral, front vowel

Key differences:
1. /b/ vs /f/: Bilabial plosive vs Labiodental fricative (VERY different visually!)
2. /ɑ/ vs /æ/: Different mouth opening
3. Word length: 3 phonemes vs 6 phonemes
4. Timing: "bob" is quick, "family" is longer

Let's analyze what the model is actually seeing in the data.
"""

import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

print("="*70)
print("DEEP FEATURE ANALYSIS: BOB vs FAMILY")
print("="*70)

preprocessed_dir = Path('data/preprocessed/english')

# Load all bob and family samples
bob_files = sorted(preprocessed_dir.glob('*_bob_*.npy'))
family_files = sorted(preprocessed_dir.glob('*_family_*.npy'))

print(f"\nLoaded:")
print(f"  Bob: {len(bob_files)} videos")
print(f"  Family: {len(family_files)} videos")

# Load data
bob_data = [np.load(f) for f in bob_files]
family_data = [np.load(f) for f in family_files]

print(f"\nData shape: {bob_data[0].shape}")  # (75, 330)

# ==================================================================
# ANALYSIS 1: Feature Statistics
# ==================================================================
print("\n" + "="*70)
print("ANALYSIS 1: Feature Statistics")
print("="*70)

bob_means = [d.mean(axis=0) for d in bob_data]  # Mean across time, per feature
family_means = [d.mean(axis=0) for d in family_data]

bob_mean_avg = np.mean(bob_means, axis=0)  # Average across all bob videos
family_mean_avg = np.mean(family_means, axis=0)

# Find most discriminative features
feature_diff = np.abs(bob_mean_avg - family_mean_avg)
top_features = np.argsort(feature_diff)[-20:][::-1]  # Top 20

print(f"\nTop 20 Most Discriminative Features:")
print(f"{'Feature':<10} {'Bob Mean':<12} {'Family Mean':<12} {'Difference':<12}")
print("-"*70)
for idx in top_features[:10]:
    print(f"{idx:<10} {bob_mean_avg[idx]:>11.6f}  {family_mean_avg[idx]:>11.6f}  {feature_diff[idx]:>11.6f}")

# Overall statistics
print(f"\nOverall Statistics:")
print(f"  Bob global mean: {np.mean(bob_mean_avg):.6f}")
print(f"  Family global mean: {np.mean(family_mean_avg):.6f}")
print(f"  Global difference: {abs(np.mean(bob_mean_avg) - np.mean(family_mean_avg)):.6f}")
print(f"  Max feature difference: {np.max(feature_diff):.6f}")
print(f"  Min feature difference: {np.min(feature_diff):.6f}")
print(f"  Mean feature difference: {np.mean(feature_diff):.6f}")

# ==================================================================
# ANALYSIS 2: Temporal Patterns
# ==================================================================
print("\n" + "="*70)
print("ANALYSIS 2: Temporal Patterns")
print("="*70)

# Average temporal profile for each word
bob_temporal = np.mean([d.mean(axis=1) for d in bob_data], axis=0)  # (75,)
family_temporal = np.mean([d.mean(axis=1) for d in family_data], axis=0)

print(f"\nTemporal Statistics:")
print(f"  Bob temporal mean: {bob_temporal.mean():.6f}")
print(f"  Family temporal mean: {family_temporal.mean():.6f}")
print(f"  Temporal difference: {abs(bob_temporal.mean() - family_temporal.mean()):.6f}")

# Find where temporal differences are largest
temporal_diff = np.abs(bob_temporal - family_temporal)
peak_frame = np.argmax(temporal_diff)

print(f"\nPeak temporal difference at frame {peak_frame}/75")
print(f"  Bob value: {bob_temporal[peak_frame]:.6f}")
print(f"  Family value: {family_temporal[peak_frame]:.6f}")
print(f"  Difference: {temporal_diff[peak_frame]:.6f}")

# ==================================================================
# ANALYSIS 3: Variance Analysis
# ==================================================================
print("\n" + "="*70)
print("ANALYSIS 3: Within-Class Variance")
print("="*70)

# Calculate within-class variance
bob_vars = [d.var() for d in bob_data]
family_vars = [d.var() for d in family_data]

print(f"\nWithin-class variance:")
print(f"  Bob variance (mean): {np.mean(bob_vars):.6f}")
print(f"  Family variance (mean): {np.mean(family_vars):.6f}")

# Between-class variance
all_bob_flat = np.concatenate([d.flatten() for d in bob_data])
all_family_flat = np.concatenate([d.flatten() for d in family_data])

bob_global_var = np.var(all_bob_flat)
family_global_var = np.var(all_family_flat)

print(f"\nGlobal variance:")
print(f"  Bob: {bob_global_var:.6f}")
print(f"  Family: {family_global_var:.6f}")

# Signal-to-noise ratio
between_class_var = (np.mean(bob_mean_avg) - np.mean(family_mean_avg)) ** 2
within_class_var = (bob_global_var + family_global_var) / 2
snr = between_class_var / within_class_var if within_class_var > 0 else 0

print(f"\nSignal-to-Noise Ratio: {snr:.6f}")
if snr < 0.001:
    print("⚠️  WARNING: Very low SNR! Between-class variance << within-class variance")
    print("   This means the differences BETWEEN words are much smaller than")
    print("   the differences WITHIN each word (due to recording variations)")

# ==================================================================
# ANALYSIS 4: Sample Similarity
# ==================================================================
print("\n" + "="*70)
print("ANALYSIS 4: Sample Similarity (Euclidean Distance)")
print("="*70)

# Calculate pairwise distances
def euclidean_dist(a, b):
    return np.sqrt(np.sum((a.flatten() - b.flatten()) ** 2))

# Within-class distances
bob_bob_dists = []
for i in range(len(bob_data)):
    for j in range(i+1, len(bob_data)):
        bob_bob_dists.append(euclidean_dist(bob_data[i], bob_data[j]))

family_family_dists = []
for i in range(len(family_data)):
    for j in range(i+1, len(family_data)):
        family_family_dists.append(euclidean_dist(family_data[i], family_data[j]))

# Between-class distances
bob_family_dists = []
for b in bob_data[:20]:  # Sample 20 to avoid too many calculations
    for f in family_data[:20]:
        bob_family_dists.append(euclidean_dist(b, f))

print(f"\nDistances:")
print(f"  Bob-Bob (within-class): {np.mean(bob_bob_dists):.2f} ± {np.std(bob_bob_dists):.2f}")
print(f"  Family-Family (within-class): {np.mean(family_family_dists):.2f} ± {np.std(family_family_dists):.2f}")
print(f"  Bob-Family (between-class): {np.mean(bob_family_dists):.2f} ± {np.std(bob_family_dists):.2f}")

ratio = np.mean(bob_family_dists) / np.mean(bob_bob_dists)
print(f"\nSeparability Ratio: {ratio:.4f}")

if ratio < 1.1:
    print("⚠️  CRITICAL ISSUE: Between-class distance ≈ within-class distance!")
    print("   The videos of SAME word are as different from each other")
    print("   as they are from the OTHER word!")
    print("\n   This suggests:")
    print("   1. Recording conditions vary too much (lighting, position, etc.)")
    print("   2. Feature extraction may not be capturing discriminative info")
    print("   3. Normalization may still be affecting separability")
elif ratio < 1.5:
    print("⚠️  LOW SEPARABILITY: Classes are close together")
    print("   Model needs high capacity and careful training")
else:
    print("✓ GOOD SEPARABILITY: Classes are well-separated")

# ==================================================================
# ANALYSIS 5: Feature Correlation
# ==================================================================
print("\n" + "="*70)
print("ANALYSIS 5: Feature Correlation")
print("="*70)

# Check if features are highly correlated (redundant)
bob_flat = np.array([d.flatten() for d in bob_data[:10]])  # (10, 75*330)
corr_matrix = np.corrcoef(bob_flat.T)  # Correlation between features

high_corr = np.sum(np.abs(corr_matrix) > 0.95) - bob_flat.shape[1]  # Subtract diagonal
total_pairs = bob_flat.shape[1] * (bob_flat.shape[1] - 1)

print(f"\nHighly correlated feature pairs (>0.95): {high_corr}/{total_pairs}")
print(f"Percentage: {100*high_corr/total_pairs:.2f}%")

if high_corr / total_pairs > 0.1:
    print("⚠️  Many features are highly correlated!")
    print("   Consider dimensionality reduction (PCA, etc.)")

# ==================================================================
# CONCLUSION
# ==================================================================
print("\n" + "="*70)
print("DIAGNOSIS")
print("="*70)

issues = []

if snr < 0.001:
    issues.append("Very low signal-to-noise ratio")
if ratio < 1.1:
    issues.append("Poor class separability (within-class variance too high)")
if np.mean(feature_diff) < 0.01:
    issues.append("Small feature differences between classes")

if issues:
    print("\n🔴 IDENTIFIED ISSUES:")
    for i, issue in enumerate(issues, 1):
        print(f"  {i}. {issue}")
    
    print("\n💡 SOLUTIONS:")
    print("  1. Add more diverse training samples per word")
    print("  2. Improve recording consistency (same lighting, position)")
    print("  3. Use more discriminative features")
    print("  4. Try feature selection (use only most discriminative features)")
    print("  5. Use deeper model with more capacity")
    print("  6. Apply stronger regularization to handle high variance")
else:
    print("\n✓ Data looks separable!")
    print("  The issue is likely in the model or training process")
    print("  Try: advanced model, more epochs, lower learning rate")

print("\n" + "="*70)
