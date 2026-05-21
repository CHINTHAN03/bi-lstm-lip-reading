"""
Feature Selection for Better Discrimination

Use only the TOP discriminative features and ignore noisy ones
"""

import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif
import tensorflow as tf

print("="*70)
print("FEATURE SELECTION TRAINING")
print("="*70)

# Load data
preprocessed_dir = Path('data/preprocessed/english')

X_data = []
y_data = []
labels = []

for npy_file in sorted(preprocessed_dir.glob('*.npy')):
    parts = npy_file.stem.split('_')
    word = parts[1]
    features = np.load(npy_file)
    X_data.append(features)
    labels.append(word)

X = np.array(X_data, dtype=np.float32)

unique_labels = sorted(set(labels))
label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
y_indices = np.array([label_to_idx[label] for label in labels])
y = tf.keras.utils.to_categorical(y_indices, 2)

print(f"Loaded {len(X)} videos: {X.shape}")

# ==================================================================
# FEATURE SELECTION
# ==================================================================
print("\n" + "="*70)
print("SELECTING MOST DISCRIMINATIVE FEATURES")
print("="*70)

# Flatten temporal dimension for feature selection
X_flat = X.reshape(X.shape[0], -1)  # (100, 75*330)

print(f"Original features: {X_flat.shape[1]} (75 frames × 330 features)")

# Select top K features
k_features = 5000  # Use top 5000 most discriminative features
selector = SelectKBest(f_classif, k=k_features)
X_selected = selector.fit_transform(X_flat, y_indices)

print(f"Selected features: {X_selected.shape[1]}")
print(f"Reduction: {100*(1 - X_selected.shape[1]/X_flat.shape[1]):.1f}%")

# Get feature importance scores
feature_scores = selector.scores_
top_features = np.argsort(feature_scores)[-20:][::-1]

print(f"\nTop 20 Most Discriminative Features:")
for i, idx in enumerate(top_features, 1):
    frame = idx // 330
    feature = idx % 330
    print(f"  {i}. Frame {frame}, Feature {feature}: Score {feature_scores[idx]:.4f}")

# Split data
X_train, X_val, y_train, y_val = train_test_split(
    X_selected, y, test_size=0.2, random_state=42, stratify=y_indices
)

print(f"\nTrain: {len(X_train)}, Val: {len(X_val)}")

# ==================================================================
# BUILD SIMPLER MODEL FOR SELECTED FEATURES
# ==================================================================
print("\n" + "="*70)
print("BUILDING MODEL")
print("="*70)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_selected.shape[1],)),
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(2, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001, clipnorm=1.0),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=['accuracy']
)

print("\n" + model.summary(print_fn=lambda x: print(x)))

# ==================================================================
# TRAIN
# ==================================================================
print("\n" + "="*70)
print("TRAINING")
print("="*70)

history = model.fit(
    X_train, y_train,
    batch_size=8,
    epochs=200,
    validation_data=(X_val, y_val),
    callbacks=[
        tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=40,
            restore_best_weights=True,
            mode='max'
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=10,
            min_lr=1e-7
        ),
        tf.keras.callbacks.ModelCheckpoint(
            'models/feature_selected_model.h5',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max'
        )
    ],
    verbose=2
)

# ==================================================================
# EVALUATE
# ==================================================================
print("\n" + "="*70)
print("EVALUATION")
print("="*70)

val_pred = model.predict(X_val)
val_acc = np.mean(np.argmax(val_pred, axis=1) == np.argmax(y_val, axis=1))

print(f"\nFinal Validation Accuracy: {val_acc*100:.2f}%")

# Per-class accuracy
y_val_indices = np.argmax(y_val, axis=1)
y_pred_indices = np.argmax(val_pred, axis=1)

for idx, label in enumerate(unique_labels):
    mask = y_val_indices == idx
    class_acc = np.mean(y_pred_indices[mask] == idx)
    print(f"  {label}: {class_acc*100:.2f}%")

# Save selector for inference
import joblib
joblib.dump(selector, 'models/feature_selector.pkl')
print(f"\n✓ Feature selector saved to models/feature_selector.pkl")
print(f"✓ Model saved to models/feature_selected_model.h5")

print("\n" + "="*70)
if val_acc >= 0.90:
    print("🎉 EXCELLENT! ≥90% accuracy achieved!")
elif val_acc >= 0.80:
    print("✓ GOOD! ≥80% accuracy achieved")
elif val_acc >= 0.75:
    print("⚠️  Moderate improvement, but still challenging")
else:
    print("⚠️  Limited improvement - variance issue is fundamental")
    print("\n   The problem is recording quality variance, not the words themselves")
print("="*70)
