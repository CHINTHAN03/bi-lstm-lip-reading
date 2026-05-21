"""
Generate global normalization statistics from preprocessed data
"""
import numpy as np
from pathlib import Path
import pickle

print("Loading all preprocessed samples...")
all_features = []

preprocessed_dir = Path('./data/preprocessed/english')
npy_files = list(preprocessed_dir.glob('*.npy'))

print(f"Found {len(npy_files)} preprocessed files")

for i, fpath in enumerate(npy_files):
    if i % 100 == 0:
        print(f"  Loading {i}/{len(npy_files)}...")
    
    features = np.load(fpath)
    all_features.append(features)

# Stack all features
print("Computing global statistics...")
all_features = np.vstack(all_features)

# Compute mean and std
global_mean = np.mean(all_features, axis=0)
global_std = np.std(all_features, axis=0)
global_min = np.min(all_features, axis=0)
global_max = np.max(all_features, axis=0)

stats = {
    'mean': global_mean,
    'std': global_std,
    'min': global_min,
    'max': global_max
}

# Save to file
output_path = './models/global_normalization_stats.pkl'
with open(output_path, 'wb') as f:
    pickle.dump(stats, f)

print(f"\n✓ Saved global normalization stats to {output_path}")
print(f"  Mean shape: {global_mean.shape}")
print(f"  Mean range: [{global_mean.min():.4f}, {global_mean.max():.4f}]")
print(f"  Std range: [{global_std.min():.4f}, {global_std.max():.4f}]")
