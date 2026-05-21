"""
Check if preprocessed data for different classes is actually different
"""
import numpy as np
from pathlib import Path

print("="*70)
print("CHECKING CLASS DIFFERENCES IN PREPROCESSED DATA")
print("="*70)

# Load samples from each class
english_dir = Path('./data/preprocessed/english')
kannada_dir = Path('./data/preprocessed/kannada')

# Get first file from each word
bob_file = list(english_dir.glob('bob_*.npy'))[0]
family_file = list(english_dir.glob('family_*.npy'))[0]
kutumba_file = list(kannada_dir.glob('ಕುಟುಂಬ_*.npy'))[0]
basava_file = list(kannada_dir.glob('ಬಸವ_*.npy'))[0]

# Load data
bob_data = np.load(bob_file)
family_data = np.load(family_file)
kutumba_data = np.load(kutumba_file)
basava_data = np.load(basava_file)

print(f"\n📊 SAMPLE STATISTICS:")
print(f"\nbob:")
print(f"  Shape: {bob_data.shape}")
print(f"  Mean: {bob_data.mean():.6f}, Std: {bob_data.std():.6f}")
print(f"  Range: [{bob_data.min():.2f}, {bob_data.max():.2f}]")
print(f"  First 5 features: {bob_data[0, :5]}")

print(f"\nfamily:")
print(f"  Shape: {family_data.shape}")
print(f"  Mean: {family_data.mean():.6f}, Std: {family_data.std():.6f}")
print(f"  Range: [{family_data.min():.2f}, {family_data.max():.2f}]")
print(f"  First 5 features: {family_data[0, :5]}")

print(f"\nಕುಟುಂಬ (kutumba):")
print(f"  Shape: {kutumba_data.shape}")
print(f"  Mean: {kutumba_data.mean():.6f}, Std: {kutumba_data.std():.6f}")
print(f"  Range: [{kutumba_data.min():.2f}, {kutumba_data.max():.2f}]")
print(f"  First 5 features: {kutumba_data[0, :5]}")

print(f"\nಬಸವ (basava):")
print(f"  Shape: {basava_data.shape}")
print(f"  Mean: {basava_data.mean():.6f}, Std: {basava_data.std():.6f}")
print(f"  Range: [{basava_data.min():.2f}, {basava_data.max():.2f}]")
print(f"  First 5 features: {basava_data[0, :5]}")

# Calculate pairwise differences
print(f"\n🔍 PAIRWISE DIFFERENCES (Mean Absolute Difference):")
classes = [('bob', bob_data), ('family', family_data), 
           ('kutumba', kutumba_data), ('basava', basava_data)]

for i, (name1, data1) in enumerate(classes):
    for name2, data2 in classes[i+1:]:
        diff = np.abs(data1 - data2).mean()
        print(f"  {name1} vs {name2}: {diff:.6f}")

# Check if any are identical or very similar
print(f"\n⚠️  WARNINGS:")
if np.allclose(bob_data, family_data):
    print("  ❌ bob and family are IDENTICAL!")
if np.allclose(kutumba_data, basava_data):
    print("  ❌ kutumba and basava are IDENTICAL!")
if np.allclose(bob_data, kutumba_data):
    print("  ❌ bob and kutumba are IDENTICAL!")

# Check if all normalized similarly
all_means = [d.mean() for _, d in classes]
all_stds = [d.std() for _, d in classes]

if max(all_means) - min(all_means) < 0.01 and max(all_stds) - min(all_stds) < 0.01:
    print("  ⚠️  All classes have very similar statistics (might be hard to distinguish)")
    print(f"     Mean range: [{min(all_means):.6f}, {max(all_means):.6f}]")
    print(f"     Std range: [{min(all_stds):.6f}, {max(all_stds):.6f}]")
else:
    print("  ✅ Classes show statistical variation")

print("\n" + "="*70)
