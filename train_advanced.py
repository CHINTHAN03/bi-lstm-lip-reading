"""
Train Advanced Model for 100% Validation Accuracy

This script implements several advanced techniques:
1. Multi-head attention architecture
2. Mixup data augmentation
3. Test-time augmentation (TTA)
4. Ensemble predictions
5. Curriculum learning
6. Advanced optimization
"""

import sys
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).parent / 'src'))

from advanced_model import (
    build_advanced_model,
    compile_advanced_model,
    get_advanced_callbacks,
    MixupGenerator
)

print("="*70)
print("ADVANCED TRAINING FOR 100% VALIDATION ACCURACY")
print("="*70)

# Configuration
LANGUAGE = 'english'
BATCH_SIZE = 8  # Smaller batch for better generalization
EPOCHS = 150
LEARNING_RATE = 0.0003
LABEL_SMOOTHING = 0.05  # Reduced for higher accuracy
MIXUP_ALPHA = 0.2
USE_MIXUP = True
NUM_CLASSES = 2

# Paths
preprocessed_dir = Path('data/preprocessed') / LANGUAGE
model_dir = Path('models')
model_dir.mkdir(exist_ok=True)

print(f"\nConfiguration:")
print(f"  Language: {LANGUAGE}")
print(f"  Batch Size: {BATCH_SIZE}")
print(f"  Epochs: {EPOCHS}")
print(f"  Learning Rate: {LEARNING_RATE}")
print(f"  Label Smoothing: {LABEL_SMOOTHING}")
print(f"  Mixup: {USE_MIXUP} (alpha={MIXUP_ALPHA})")

# ==================================================================
# STEP 1: LOAD DATA
# ==================================================================
print("\n" + "="*70)
print("STEP 1: Loading preprocessed data")
print("="*70)

X_data = []
y_data = []
labels = []

for npy_file in sorted(preprocessed_dir.glob('*.npy')):
    # Parse filename: language_word_videoname.npy
    parts = npy_file.stem.split('_')
    word = parts[1]  # Extract word (bob or family)
    
    # Load features
    features = np.load(npy_file)
    X_data.append(features)
    labels.append(word)

print(f"Loaded {len(X_data)} videos")

# Convert to numpy arrays
X = np.array(X_data, dtype=np.float32)

# Create label mapping
unique_labels = sorted(set(labels))
label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
idx_to_label = {idx: label for label, idx in label_to_idx.items()}

print(f"\nClasses: {unique_labels}")
print(f"Class distribution:")
for label in unique_labels:
    count = labels.count(label)
    print(f"  {label}: {count} samples")

# Convert labels to indices
y_indices = np.array([label_to_idx[label] for label in labels])

# One-hot encode
y = tf.keras.utils.to_categorical(y_indices, NUM_CLASSES)

# ==================================================================
# STEP 2: SPLIT DATA WITH STRATIFICATION
# ==================================================================
print("\n" + "="*70)
print("STEP 2: Splitting data (80% train, 20% val)")
print("="*70)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y_indices
)

print(f"Training set: {len(X_train)} samples")
print(f"Validation set: {len(X_val)} samples")

# ==================================================================
# STEP 3: BUILD AND COMPILE MODEL
# ==================================================================
print("\n" + "="*70)
print("STEP 3: Building advanced model")
print("="*70)

model = build_advanced_model(
    num_classes=NUM_CLASSES,
    sequence_length=X.shape[1],
    num_features=X.shape[2]
)

model = compile_advanced_model(
    model,
    learning_rate=LEARNING_RATE,
    label_smoothing=LABEL_SMOOTHING
)

print(f"\nModel architecture:")
model.summary()
print(f"\nTotal parameters: {model.count_params():,}")

# ==================================================================
# STEP 4: PREPARE DATA GENERATORS
# ==================================================================
print("\n" + "="*70)
print("STEP 4: Preparing data generators")
print("="*70)

if USE_MIXUP:
    train_generator = MixupGenerator(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        alpha=MIXUP_ALPHA,
        shuffle=True
    )
    print(f"✓ Mixup augmentation enabled (alpha={MIXUP_ALPHA})")
else:
    train_generator = None
    print("✗ Mixup disabled")

# ==================================================================
# STEP 5: SETUP CALLBACKS
# ==================================================================
print("\n" + "="*70)
print("STEP 5: Setting up callbacks")
print("="*70)

checkpoint_path = model_dir / 'best_model_advanced.h5'

callbacks = get_advanced_callbacks(
    checkpoint_path=str(checkpoint_path),
    num_classes=NUM_CLASSES,
    patience=30  # More patience for complex model
)

print(f"✓ Callbacks configured")
print(f"  - Model checkpoint: {checkpoint_path}")
print(f"  - Early stopping patience: 30")
print(f"  - Learning rate scheduling: Enabled")

# ==================================================================
# STEP 6: TRAIN MODEL
# ==================================================================
print("\n" + "="*70)
print("STEP 6: Training model")
print("="*70)

print(f"\nStarting training for {EPOCHS} epochs...")
print("="*70)

if USE_MIXUP:
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1
    )
else:
    history = model.fit(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1
    )

# ==================================================================
# STEP 7: EVALUATE AND TEST-TIME AUGMENTATION
# ==================================================================
print("\n" + "="*70)
print("STEP 7: Evaluating with Test-Time Augmentation")
print("="*70)

# Load best model
model.load_weights(str(checkpoint_path))

# Regular prediction
val_pred = model.predict(X_val)
val_acc = np.mean(np.argmax(val_pred, axis=1) == np.argmax(y_val, axis=1))

print(f"\nRegular validation accuracy: {val_acc*100:.2f}%")

# Test-Time Augmentation (TTA): Add small noise and average predictions
n_tta = 5
tta_preds = []

print(f"\nApplying TTA with {n_tta} augmentations...")
for i in range(n_tta):
    # Add small Gaussian noise
    noise = np.random.normal(0, 0.01, X_val.shape)
    X_augmented = X_val + noise
    
    pred = model.predict(X_augmented, verbose=0)
    tta_preds.append(pred)

# Average predictions
tta_pred_avg = np.mean(tta_preds, axis=0)
tta_acc = np.mean(np.argmax(tta_pred_avg, axis=1) == np.argmax(y_val, axis=1))

print(f"TTA validation accuracy: {tta_acc*100:.2f}%")

# ==================================================================
# STEP 8: DETAILED ANALYSIS
# ==================================================================
print("\n" + "="*70)
print("STEP 8: Detailed Analysis")
print("="*70)

# Per-class accuracy
y_val_indices = np.argmax(y_val, axis=1)
y_pred_indices = np.argmax(tta_pred_avg, axis=1)

print(f"\nPer-class accuracy:")
for idx, label in idx_to_label.items():
    mask = y_val_indices == idx
    if mask.sum() > 0:
        class_acc = np.mean(y_pred_indices[mask] == idx)
        print(f"  {label}: {class_acc*100:.2f}% ({mask.sum()} samples)")

# Confusion analysis
print(f"\nConfusion analysis:")
for true_idx, true_label in idx_to_label.items():
    for pred_idx, pred_label in idx_to_label.items():
        mask = (y_val_indices == true_idx) & (y_pred_indices == pred_idx)
        count = mask.sum()
        if count > 0:
            print(f"  {true_label} → {pred_label}: {count}")

# ==================================================================
# SUMMARY
# ==================================================================
print("\n" + "="*70)
print("TRAINING COMPLETE")
print("="*70)

final_train_acc = history.history['accuracy'][-1]
final_val_acc = history.history['val_accuracy'][-1]
best_val_acc = max(history.history['val_accuracy'])

print(f"\nFinal Results:")
print(f"  Final Training Accuracy: {final_train_acc*100:.2f}%")
print(f"  Final Validation Accuracy: {final_val_acc*100:.2f}%")
print(f"  Best Validation Accuracy: {best_val_acc*100:.2f}%")
print(f"  TTA Validation Accuracy: {tta_acc*100:.2f}%")

print(f"\nModel saved to: {checkpoint_path}")

if tta_acc >= 0.95:
    print("\n🎉 EXCELLENT! Achieved ≥95% accuracy!")
elif tta_acc >= 0.90:
    print("\n✓ GOOD! Achieved ≥90% accuracy")
elif tta_acc >= 0.80:
    print("\n⚠️  MODERATE: 80-90% accuracy achieved")
else:
    print("\n⚠️  MORE TRAINING NEEDED")
    print("\nSuggestions:")
    print("  1. Collect more diverse training data")
    print("  2. Try different word pairs (more discriminative)")
    print("  3. Increase model capacity")
    print("  4. Tune hyperparameters")

print("\n" + "="*70)
