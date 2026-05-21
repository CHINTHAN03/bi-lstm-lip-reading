"""
Analyze the actual lip movement differences between ಕುಟುಂಬ and ಬಸವ
"""

import numpy as np
import glob
import os

print("Loading preprocessed Kannada files...")
kannada_files = glob.glob('data/preprocessed/kannada/*.npy')

# Separate by word
kutumba_features = []
basava_features = []

for file_path in kannada_files:
    features = np.load(file_path)
    filename = os.path.basename(file_path)
    
    if 'ಕುಟುಂಬ' in filename:
        kutumba_features.append(features)
    elif 'ಬಸವ' in filename:
        basava_features.append(features)

kutumba_features = np.array(kutumba_features)
basava_features = np.array(basava_features)

print(f"\nಕುಟುಂಬ samples: {len(kutumba_features)}")
print(f"ಬಸವ samples: {len(basava_features)}")

# Calculate statistics
kutumba_mean = np.mean(kutumba_features, axis=0)  # Average across all samples
basava_mean = np.mean(basava_features, axis=0)

kutumba_std = np.std(kutumba_features, axis=0)
basava_std = np.std(basava_features, axis=0)

# Calculate differences
diff = np.abs(kutumba_mean - basava_mean)
combined_std = (kutumba_std + basava_std) / 2

# Calculate separability (signal-to-noise ratio)
separability = diff / (combined_std + 1e-6)

print("\n" + "="*60)
print("LIP MOVEMENT ANALYSIS")
print("="*60)

print(f"\nFeature dimensions: {kutumba_mean.shape}")
print(f"Frames: {kutumba_features.shape[1]}")
print(f"Features per frame: {kutumba_features.shape[2]}")

# Overall statistics
print(f"\nOverall mean difference: {np.mean(diff):.4f}")
print(f"Max difference: {np.max(diff):.4f}")
print(f"Min difference: {np.min(diff):.4f}")

print(f"\nAverage separability: {np.mean(separability):.4f}")
print(f"Max separability: {np.max(separability):.4f}")

# Find most discriminative features
top_k = 20
top_indices = np.argsort(separability.flatten())[-top_k:][::-1]

print(f"\nTop {top_k} most discriminative features:")
for i, idx in enumerate(top_indices):
    frame_idx = idx // kutumba_mean.shape[1]
    feature_idx = idx % kutumba_mean.shape[1]
    sep = separability.flatten()[idx]
    
    kutumba_val = kutumba_mean.flatten()[idx]
    basava_val = basava_mean.flatten()[idx]
    
    print(f"  {i+1}. Frame {frame_idx:2d}, Feature {feature_idx:3d}: "
          f"separability={sep:6.2f} | ಕುಟುಂಬ={kutumba_val:7.3f}, ಬಸವ={basava_val:7.3f}")

# Check variance within each class
kutumba_variance = np.var(kutumba_features, axis=0)
basava_variance = np.var(basava_features, axis=0)

print(f"\n" + "="*60)
print("WITHIN-CLASS VARIANCE")
print("="*60)
print(f"ಕುಟುಂಬ average variance: {np.mean(kutumba_variance):.4f}")
print(f"ಬಸವ average variance: {np.mean(basava_variance):.4f}")

between_class_var = np.var([kutumba_mean, basava_mean], axis=0)
print(f"\nBetween-class variance: {np.mean(between_class_var):.4f}")

# Calculate variance ratio
variance_ratio = np.mean(between_class_var) / (np.mean(kutumba_variance) + np.mean(basava_variance))
print(f"Variance ratio (between/within): {variance_ratio:.4f}")

print("\n" + "="*60)
print("DIAGNOSIS")
print("="*60)

if variance_ratio > 0.5:
    print("✓ Classes are WELL SEPARATED")
    print("  The lip movements ARE significantly different")
    print("  Problem is likely in LIVE INFERENCE, not training data")
elif variance_ratio > 0.2:
    print("⚠️  Classes have MODERATE separation")
    print("  Some overlap in lip movements")
elif variance_ratio > 0.1:
    print("⚠️  Classes have LOW separation")
    print("  Lip movements are quite similar")
else:
    print("❌ Classes are POORLY separated")
    print("  Lip movements are too similar")

# Check if variance-robust augmentation helped
if np.mean(kutumba_variance) > 0.01 and np.mean(basava_variance) > 0.01:
    print("\n✓ Good variance in training data (augmentation worked)")
else:
    print("\n⚠️  Low variance in training data")

print("\n" + "="*60)
print("RECOMMENDATION")
print("="*60)

if variance_ratio > 0.3:
    print("The training data looks GOOD. The problem is:")
    print("  1. Your LIVE pronunciation differs from training videos")
    print("  2. Different recording conditions (lighting, angle, distance)")
    print("  3. Preprocessing might differ between training and live")
    print("\nSOLUTION:")
    print("  • Test with the SAME recording setup as training")
    print("  • Check if global normalization is applied consistently")
    print("  • Verify temporal features are computed the same way")
else:
    print("The words ARE too similar. Consider:")
    print("  • Using different words with more distinct lip shapes")
    print("  • Adding more training data")
    print("  • Using a different feature extraction method")
