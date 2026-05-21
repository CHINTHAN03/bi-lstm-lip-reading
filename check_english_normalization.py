"""
Check English model for same normalization issue
"""
import numpy as np
from pathlib import Path

preprocessed_dir = Path('data/preprocessed/english')

print("\n" + "="*70)
print("ENGLISH MODEL - NORMALIZATION CHECK")
print("="*70)

# Load preprocessed files for each class
words = {}
for word_dir in ['bob', 'family']:
    files = list(preprocessed_dir.glob(f'{word_dir}_*.npy'))
    print(f"\n📂 {word_dir}: Found {len(files)} preprocessed files")
    
    if files:
        # Load first 5 samples
        samples = []
        for f in files[:5]:
            data = np.load(f)
            samples.append(data)
        
        all_data = np.vstack(samples)
        words[word_dir] = all_data
        
        print(f"   Shape: {all_data.shape}")
        print(f"   Mean: {np.mean(all_data):.6f}")
        print(f"   Std: {np.std(all_data):.6f}")
        print(f"   Min: {np.min(all_data):.6f}")
        print(f"   Max: {np.max(all_data):.6f}")

# Compare
if len(words) == 2:
    word_names = list(words.keys())
    data1 = words[word_names[0]]
    data2 = words[word_names[1]]
    
    mean_diff = abs(np.mean(data1) - np.mean(data2))
    std_diff = abs(np.std(data1) - np.std(data2))
    
    print(f"\n" + "="*70)
    print(f"COMPARISON: {word_names[0]} vs {word_names[1]}")
    print("="*70)
    print(f"Mean difference: {mean_diff:.6f}")
    print(f"Std difference: {std_diff:.6f}")
    
    if mean_diff < 0.01 and std_diff < 0.01:
        print("\n⚠️  SAME PROBLEM! English model has identical distributions!")
        print("   This model will also fail to learn properly.")
        print("\n🔧 SOLUTION: Delete preprocessed files and reprocess:")
        print('   Remove-Item "data\\preprocessed\\english\\*.npy" -Force')
    else:
        print("\n✓ English model looks okay - classes are distinguishable")
        print(f"  Mean difference: {mean_diff:.3f}")
        print(f"  This should be enough for the model to learn")

print("\n" + "="*70 + "\n")
