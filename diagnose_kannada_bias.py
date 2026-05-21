"""
Diagnose why Kannada model is biased toward ಕುಟುಂಬ
"""

import numpy as np
from tensorflow import keras
import json
from src.model import AttentionLayer
import glob
import os

print("Loading Kannada model and data...")
model = keras.models.load_model('models/best_model_kannada.h5', custom_objects={'AttentionLayer': AttentionLayer})

# Load class mapping
with open('models/class_mapping_kannada.json', 'r', encoding='utf-8') as f:
    mapping_data = json.load(f)
    idx_to_label = mapping_data['idx_to_label']

# Load all preprocessed Kannada files
print("Loading preprocessed files...")
kannada_files = glob.glob('data/preprocessed/kannada/*.npy')
print(f"Found {len(kannada_files)} preprocessed files")

# Load features and labels
features_list = []
labels_list = []

for file_path in kannada_files:
    features = np.load(file_path)
    # Extract label from filename (e.g., "kannada_ಕುಟುಂಬ_001.npy")
    filename = os.path.basename(file_path)
    if 'ಕುಟುಂಬ' in filename:
        label = 0
    elif 'ಬಸವ' in filename:
        label = 1
    else:
        continue
    
    features_list.append(features)
    labels_list.append(label)

features = np.array(features_list)
labels = np.array(labels_list)

print(f"\nTotal samples: {len(features)}")
print(f"Classes: {idx_to_label}")

# Separate by class
kutumba_features = features[labels == 0]
basava_features = features[labels == 1]

print(f"\nಕುಟುಂಬ samples: {len(kutumba_features)}")
print(f"ಬಸವ samples: {len(basava_features)}")

# Test on random samples from each class
print("\n" + "="*60)
print("TESTING RANDOM SAMPLES FROM TRAINING DATA")
print("="*60)

def test_samples(samples, true_label, num_tests=10):
    correct = 0
    confidences = []
    
    # Randomly select samples
    indices = np.random.choice(len(samples), min(num_tests, len(samples)), replace=False)
    
    for idx in indices:
        sample = samples[idx:idx+1]  # Keep batch dimension
        pred = model.predict(sample, verbose=0)
        pred_class = np.argmax(pred[0])
        confidence = pred[0][pred_class]
        confidences.append(confidence)
        
        is_correct = pred_class == true_label
        if is_correct:
            correct += 1
        
        status = "✓" if is_correct else "✗"
        print(f"  {status} True: {idx_to_label[str(true_label)][:15]:20s} | Pred: {idx_to_label[str(pred_class)][:15]:20s} | Conf: {confidence:.1%}")
    
    avg_conf = np.mean(confidences)
    print(f"\n  Accuracy: {correct}/{num_tests} = {correct/num_tests:.1%}")
    print(f"  Avg Confidence: {avg_conf:.1%}\n")
    
    return correct/num_tests, avg_conf

print("\nಕುಟುಂಬ (kutumba) samples:")
kutumba_acc, kutumba_conf = test_samples(kutumba_features, 0, 20)

print("\nಬಸವ (basava) samples:")
basava_acc, basava_conf = test_samples(basava_features, 1, 20)

print("="*60)
print("ANALYSIS")
print("="*60)
print(f"ಕುಟುಂಬ: {kutumba_acc:.1%} accuracy, {kutumba_conf:.1%} avg confidence")
print(f"ಬಸವ: {basava_acc:.1%} accuracy, {basava_conf:.1%} avg confidence")

if basava_acc < 0.7:
    print("\n⚠️  Model is severely biased toward ಕುಟುಂಬ!")
    print("   This suggests:")
    print("   1. Lip movements for both words are very similar")
    print("   2. Model learned to always predict ಕುಟುಂಬ as 'safe bet'")
    print("   3. Need to record words with MORE distinct lip patterns")
    print("\n💡 SOLUTION:")
    print("   Record 2 NEW Kannada words with clearly different lip shapes:")
    print("   - ಹಲೋ (halo) - open mouth 'O' shape")
    print("   - ನಮಸ್ಕಾರ (namaskara) - vertical lip movements")
