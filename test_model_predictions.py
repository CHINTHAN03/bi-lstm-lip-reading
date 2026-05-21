"""
Test model predictions on training samples
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import numpy as np
from pathlib import Path
import tensorflow as tf
from src.model import AttentionLayer
import json

# Load model with custom objects
print("Loading model...")
model = tf.keras.models.load_model(
    './models/best_model_english.h5',
    custom_objects={'AttentionLayer': AttentionLayer}
)

# Load class mapping
with open('./models/class_mapping_english.json', 'r') as f:
    class_mapping = json.load(f)

idx_to_label = class_mapping['idx_to_label']

# Test on some family samples
print("\n" + "="*60)
print("Testing on FAMILY training samples:")
print("="*60)

family_files = list(Path('./data/preprocessed/english').glob('family*.npy'))[:10]
family_correct = 0

for fpath in family_files:
    sample = np.load(fpath)
    pred = model.predict(np.expand_dims(sample, 0), verbose=0)
    pred_class = np.argmax(pred)
    pred_label = idx_to_label[str(pred_class)]
    confidence = np.max(pred)
    
    is_correct = 'family' in pred_label.lower()
    if is_correct:
        family_correct += 1
    
    status = "✓" if is_correct else "✗"
    print(f"{status} {fpath.name[:30]:30s} -> {pred_label:20s} ({confidence:.1%})")

print(f"\nFamily accuracy: {family_correct}/{len(family_files)} = {family_correct/len(family_files):.1%}")

# Test on some bob samples
print("\n" + "="*60)
print("Testing on BOB training samples:")
print("="*60)

bob_files = list(Path('./data/preprocessed/english').glob('bob*.npy'))[:10]
bob_correct = 0

for fpath in bob_files:
    sample = np.load(fpath)
    pred = model.predict(np.expand_dims(sample, 0), verbose=0)
    pred_class = np.argmax(pred)
    pred_label = idx_to_label[str(pred_class)]
    confidence = np.max(pred)
    
    is_correct = 'bob' in pred_label.lower()
    if is_correct:
        bob_correct += 1
    
    status = "✓" if is_correct else "✗"
    print(f"{status} {fpath.name[:30]:30s} -> {pred_label:20s} ({confidence:.1%})")

print(f"\nBob accuracy: {bob_correct}/{len(bob_files)} = {bob_correct/len(bob_files):.1%}")

# Show prediction distribution
print("\n" + "="*60)
print("Detailed prediction analysis on a family sample:")
print("="*60)

sample = np.load(family_files[0])
pred = model.predict(np.expand_dims(sample, 0), verbose=0)[0]

for idx, prob in enumerate(pred):
    label = idx_to_label[str(idx)]
    print(f"  {label:20s}: {prob:.4f} ({prob*100:.2f}%)")

print(f"\nModel is predicting: {idx_to_label[str(np.argmax(pred))]} with {np.max(pred):.1%} confidence")
