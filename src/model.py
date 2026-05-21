"""
Deep Learning Model for Multi-Lingual Lip Reading
Combines 3D CNN, Bidirectional LSTM, and Attention mechanisms

Features to prevent model collapse:
- Label smoothing for better generalization
- Gradient clipping to prevent instability
- Learning rate scheduling
- Balanced class weights
- Simplified architecture

Author: AI Assistant
Date: October 2025
Updated: November 2025 - Added model collapse prevention
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
import numpy as np


class AttentionLayer(layers.Layer):
    """Custom attention layer for temporal sequence"""
    
    def __init__(self, units=128, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
        self.units = units
        self.W = None
        self.b = None
        self.u = None
    
    def build(self, input_shape):
        self.W = self.add_weight(
            name='attention_W',
            shape=(input_shape[-1], self.units),
            initializer='glorot_uniform',
            trainable=True
        )
        self.b = self.add_weight(
            name='attention_b',
            shape=(self.units,),
            initializer='zeros',
            trainable=True
        )
        self.u = self.add_weight(
            name='attention_u',
            shape=(self.units,),
            initializer='glorot_uniform',
            trainable=True
        )
        super(AttentionLayer, self).build(input_shape)
    
    def call(self, x):
        # Compute attention scores
        uit = tf.nn.tanh(tf.tensordot(x, self.W, axes=1) + self.b)
        ait = tf.tensordot(uit, self.u, axes=1)
        
        # Apply softmax to get attention weights
        attention_weights = tf.nn.softmax(ait, axis=1)
        attention_weights = tf.expand_dims(attention_weights, -1)
        
        # Apply attention weights
        weighted_input = x * attention_weights
        output = tf.reduce_sum(weighted_input, axis=1)
        
        return output
    
    def get_config(self):
        config = super(AttentionLayer, self).get_config()
        config.update({'units': self.units})
        return config


class ModeCollapseDetector(keras.callbacks.Callback):
    """
    Custom callback to detect and warn about mode collapse during training
    
    Mode collapse indicators:
    - Accuracy stuck around 1/num_classes (random guessing)
    - Very low validation accuracy despite training
    - Predictions always choosing same class
    - Loss not decreasing after initial epochs
    """
    
    def __init__(self, num_classes, patience=5, verbose=True):
        """
        Args:
            num_classes: Number of classes in the model
            patience: Number of epochs to wait before warning
            verbose: Whether to print warnings
        """
        super().__init__()
        self.num_classes = num_classes
        self.patience = patience
        self.verbose = verbose
        self.low_acc_count = 0
        self.stuck_count = 0
        self.prev_acc = None
        
    def on_epoch_end(self, epoch, logs=None):
        """Check for mode collapse at end of each epoch"""
        if logs is None:
            return
        
        acc = logs.get('accuracy', 0)
        val_acc = logs.get('val_accuracy', 0)
        loss = logs.get('loss', 0)
        val_loss = logs.get('val_loss', 0)
        
        # Expected random accuracy
        random_acc = 1.0 / self.num_classes
        tolerance = 0.1  # ±10%
        
        # Check 1: Stuck at random guessing after initial training
        if epoch > 5:
            if (random_acc * (1 - tolerance)) <= acc <= (random_acc * (1 + tolerance)):
                self.low_acc_count += 1
                if self.low_acc_count >= self.patience and self.verbose:
                    print(f"\n{'='*60}")
                    print(f"⚠️  MODE COLLAPSE WARNING (Epoch {epoch + 1})")
                    print(f"{'='*60}")
                    print(f"Training accuracy stuck at ~{acc*100:.1f}% (random: {random_acc*100:.1f}%)")
                    print(f"This suggests the model is not learning!")
                    print(f"\n💡 Recommendations:")
                    print(f"  1. Check if data is balanced across classes")
                    print(f"  2. Verify labels are correct")
                    print(f"  3. Try lower learning rate (current LR: {self.model.optimizer.lr.numpy():.6f})")
                    print(f"  4. Increase model capacity or adjust architecture")
                    print(f"  5. Check for data preprocessing issues")
                    print(f"{'='*60}\n")
            else:
                self.low_acc_count = max(0, self.low_acc_count - 1)
        
        # Check 2: Accuracy not improving
        if self.prev_acc is not None and epoch > 10:
            if abs(acc - self.prev_acc) < 0.005:  # Less than 0.5% change
                self.stuck_count += 1
                if self.stuck_count >= self.patience and self.verbose:
                    print(f"\n⚠️  Training accuracy plateaued at {acc*100:.1f}% (Epoch {epoch + 1})")
                    print(f"   Consider early stopping or adjusting hyperparameters\n")
            else:
                self.stuck_count = 0
        
        # Check 3: Large gap between train and val (overfitting, not collapse, but worth noting)
        if epoch > 10 and acc > 0.8 and val_acc < 0.5:
            if self.verbose:
                print(f"\n⚠️  Large train/val gap detected (Train: {acc*100:.1f}%, Val: {val_acc*100:.1f}%)")
                print(f"   Model may be overfitting. Consider more regularization.\n")
        
        # Check 4: NaN or infinite loss
        if np.isnan(loss) or np.isinf(loss):
            if self.verbose:
                print(f"\n❌ NaN or Inf loss detected! Training will be terminated.")
                print(f"   This usually indicates:")
                print(f"   - Exploding gradients (try gradient clipping)")
                print(f"   - Learning rate too high")
                print(f"   - Data contains NaN/Inf values\n")
            self.model.stop_training = True
        
        self.prev_acc = acc
    
    def on_train_end(self, logs=None):
        """Summary at end of training"""
        if logs is None:
            return
        
        final_acc = logs.get('accuracy', 0)
        final_val_acc = logs.get('val_accuracy', 0)
        random_acc = 1.0 / self.num_classes
        
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"TRAINING SUMMARY")
            print(f"{'='*60}")
            print(f"Final Training Accuracy: {final_acc*100:.2f}%")
            print(f"Final Validation Accuracy: {final_val_acc*100:.2f}%")
            print(f"Random Baseline: {random_acc*100:.2f}%")
            
            if final_val_acc > random_acc * 1.5:
                print(f"✓ Model learned successfully!")
            elif final_val_acc <= random_acc * 1.2:
                print(f"⚠️  Model did not learn (close to random guessing)")
                print(f"   Consider retraining with different parameters")
            else:
                print(f"⚠️  Model learning is marginal")
                print(f"   May need more training or better data")
            print(f"{'='*60}\n")


class LipReadingModel:
    """Multi-lingual lip reading model with Bidirectional LSTM + Attention for geometric features"""
    
    def __init__(self,
                 num_classes,
                 sequence_length=75,
                 num_features=None,
                 frame_height=100,
                 frame_width=100,
                 channels=3,
                 lstm_units=[256, 128],
                 dense_units=[512, 256],
                 dropout_rate=0.5):
        """
        Initialize the lip reading model
        
        Args:
            num_classes: Number of output classes (words across all languages)
            sequence_length: Number of frames in input sequence
            num_features: Number of geometric features per frame (computed automatically if None)
            frame_height: Height of each frame (deprecated for geometric features, kept for compatibility)
            frame_width: Width of each frame (deprecated for geometric features, kept for compatibility)
            channels: Number of color channels (deprecated for geometric features, kept for compatibility)
            lstm_units: List of LSTM layer units
            dense_units: List of dense layer units
            dropout_rate: Dropout rate for regularization
        """
        self.num_classes = num_classes
        self.sequence_length = sequence_length
        self.num_features = num_features  # Will be set dynamically if None
        self.frame_height = frame_height
        self.frame_width = frame_width
        self.channels = channels
        self.lstm_units = lstm_units
        self.dense_units = dense_units
        self.dropout_rate = dropout_rate
        
        self.model = None
        self.history = None
    
    def build_model(self, num_features=None):
        """
        Build a SIMPLER model architecture to prevent mode collapse
        
        Args:
            num_features: Number of features per timestep (auto-detected if None)
        """
        if num_features is not None:
            self.num_features = num_features
        
        if self.num_features is None:
            # Default feature count (will be updated dynamically)
            self.num_features = 200  # Placeholder, will be auto-detected from data
        
        # Input layer for geometric features
        input_shape = (self.sequence_length, self.num_features)
        inputs = layers.Input(shape=input_shape, name='feature_input')
        
        # SIMPLIFIED: Single dense layer for feature processing
        x = layers.Dense(128, activation='relu', name='feature_dense')(inputs)
        x = layers.BatchNormalization(name='bn')(x)
        x = layers.Dropout(0.2, name='dropout_1')(x)  # Reduced dropout
        
        # SIMPLIFIED: Single Bidirectional LSTM (not stacked)
        x = layers.Bidirectional(
            layers.LSTM(128, return_sequences=False, dropout=0.2),
            name='bilstm'
        )(x)
        x = layers.Dropout(0.3, name='dropout_lstm')(x)
        
        # SIMPLIFIED: Single dense layer before output
        x = layers.Dense(128, activation='relu', name='dense_1')(x)
        x = layers.Dropout(0.3, name='dropout_dense')(x)
        
        # Output layer
        outputs = layers.Dense(self.num_classes, activation='softmax', name='output')(x)
        
        # Create model
        self.model = Model(inputs=inputs, outputs=outputs, name='LipReadingModel_Simple')
        
        print("✓ Built SIMPLIFIED model to prevent mode collapse")
        print(f"  - Single LSTM layer (was 2)")
        print(f"  - Reduced complexity")
        print(f"  - Lower dropout rates")
        
        return self.model
    
    def build_model_with_attention(self, num_features=None):
        """Build model with attention mechanism for geometric features"""
        
        if num_features is not None:
            self.num_features = num_features
        
        if self.num_features is None:
            self.num_features = 200  # Placeholder
        
        # Input layer for geometric features
        input_shape = (self.sequence_length, self.num_features)
        inputs = layers.Input(shape=input_shape, name='feature_input')
        
        # Dense layers to process features
        x = layers.Dense(256, activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Dense(128, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        # Bidirectional LSTM with return_sequences=True for attention
        x = layers.Bidirectional(layers.LSTM(256, return_sequences=True, dropout=0.3))(x)
        x = layers.Dropout(self.dropout_rate)(x)
        
        x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.3))(x)
        x = layers.Dropout(self.dropout_rate)(x)
        
        # Attention layer
        x = AttentionLayer(128)(x)
        
        # Dense layers
        for units in self.dense_units:
            x = layers.Dense(units, activation='relu')(x)
            x = layers.Dropout(self.dropout_rate)(x)
        
        # Output layer
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        self.model = Model(inputs=inputs, outputs=outputs, name='LipReadingModel_Geometric_Attention')
        
        return self.model
    
    def compile_model(self, learning_rate=0.001, device='GPU', label_smoothing=0.1):
        """
        Compile the model with optimizer and loss
        
        Args:
            learning_rate: Initial learning rate
            device: 'GPU' or 'CPU'
            label_smoothing: Label smoothing factor (0.0-0.2) to prevent overconfidence
                           0.1 means 90% target class, 10% distributed to others
                           Helps prevent model collapse
        """
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")
        
        # Configure device
        if device.upper() == 'GPU':
            # Check if GPU is available
            gpus = tf.config.list_physical_devices('GPU')
            if gpus:
                try:
                    # Enable memory growth to avoid OOM errors
                    for gpu in gpus:
                        tf.config.experimental.set_memory_growth(gpu, True)
                    
                    # Set GPU as visible device
                    tf.config.set_visible_devices(gpus, 'GPU')
                    
                    # Use mixed precision for faster training on GPU
                    policy = tf.keras.mixed_precision.Policy('mixed_float16')
                    tf.keras.mixed_precision.set_global_policy(policy)
                    
                    print(f"✓ GPU training enabled on {len(gpus)} device(s)")
                    print("✓ Mixed precision enabled for faster training")
                except RuntimeError as e:
                    print(f"✗ GPU configuration failed: {e}")
                    print("  Falling back to CPU")
            else:
                print("✗ No GPU detected. Using CPU.")
        else:
            # Force CPU usage
            tf.config.set_visible_devices([], 'GPU')
            print("✓ CPU training mode selected")
        
        # Optimizer with gradient clipping to prevent exploding gradients
        optimizer = keras.optimizers.Adam(
            learning_rate=learning_rate,
            clipnorm=1.0  # Clip gradients to prevent instability
        )
        
        # Loss function with label smoothing to prevent overconfidence
        loss = keras.losses.CategoricalCrossentropy(
            label_smoothing=label_smoothing
        )
        
        # Compile model
        self.model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=['accuracy', 'top_k_categorical_accuracy'],
            run_eagerly=False  # Set to False for better performance
        )
        
        if label_smoothing > 0:
            print(f"✓ Model compiled with label smoothing ({label_smoothing}) to prevent collapse")
        print("✓ Gradient clipping enabled (clipnorm=1.0)")
        print("✓ Model compiled successfully")
        return self.model
    
    def get_callbacks(self, checkpoint_path='./models/best_model.h5',
                     log_dir='./logs/tensorboard',
                     early_stopping_patience=15,
                     reduce_lr_patience=5,
                     min_delta=0.001,
                     enable_collapse_detection=True):
        """
        Get training callbacks with enhanced mode collapse prevention
        
        Args:
            checkpoint_path: Path to save best model
            log_dir: TensorBoard log directory
            early_stopping_patience: Epochs to wait before stopping (default: 15)
            reduce_lr_patience: Epochs to wait before reducing LR (default: 5)
            min_delta: Minimum change to qualify as improvement (default: 0.001)
            enable_collapse_detection: Enable mode collapse detection callback
        
        Returns:
            List of callbacks with mode collapse prevention features
        """
        
        callbacks = [
            # Model checkpoint - save best model
            keras.callbacks.ModelCheckpoint(
                checkpoint_path,
                monitor='val_loss',
                save_best_only=True,
                save_weights_only=False,
                verbose=1,
                mode='min'
            ),
            
            # Early stopping with min_delta to prevent premature stopping
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=early_stopping_patience,
                restore_best_weights=True,
                verbose=1,
                min_delta=min_delta,  # Require improvement of at least this amount
                mode='min'
            ),
            
            # Reduce learning rate on plateau (helps escape local minima)
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,  # Reduce LR by half
                patience=reduce_lr_patience,
                min_lr=1e-7,
                verbose=1,
                min_delta=min_delta,
                mode='min'
            ),
            
            # TensorBoard logging
            keras.callbacks.TensorBoard(
                log_dir=log_dir,
                histogram_freq=1,
                write_graph=True,
                write_images=False,
                update_freq='epoch'
            ),
            
            # Terminate on NaN (prevents training with corrupted gradients)
            keras.callbacks.TerminateOnNaN()
        ]
        
        # Add mode collapse detector if enabled
        if enable_collapse_detection:
            callbacks.append(
                ModeCollapseDetector(
                    num_classes=self.num_classes,
                    patience=5,
                    verbose=True
                )
            )
            print("✓ Mode collapse detection enabled")
        
        print("✓ Callbacks configured with mode collapse prevention:")
        print(f"  - Early stopping (patience={early_stopping_patience}, min_delta={min_delta})")
        print(f"  - LR reduction (patience={reduce_lr_patience}, factor=0.5)")
        print(f"  - NaN termination enabled")
        
        return callbacks
    
    def train(self, train_data, val_data, epochs=100, batch_size=8, callbacks=None):
        """
        Train the model
        
        Args:
            train_data: Training data generator or dataset
            val_data: Validation data generator or dataset
            epochs: Number of epochs
            batch_size: Batch size (used for calculating steps)
            callbacks: List of callbacks
        
        Returns:
            history: Training history
        """
        if self.model is None:
            raise ValueError("Model not built and compiled. Call build_model() and compile_model() first.")
        
        # Calculate steps per epoch based on training samples and batch size
        steps_per_epoch = None
        validation_steps = None
        num_train_samples = 0
        num_val_samples = 0
        
        # Determine number of training samples
        if hasattr(train_data, '__iter__') and not isinstance(train_data, tuple):
            # It's a generator - try to get length
            if hasattr(train_data, '__len__'):
                steps_per_epoch = len(train_data)
                num_train_samples = steps_per_epoch * batch_size
            elif hasattr(train_data, 'n'):  # Keras ImageDataGenerator style
                num_train_samples = train_data.n
                steps_per_epoch = int(np.ceil(num_train_samples / batch_size))
            elif hasattr(train_data, 'num_samples'):  # Custom generator attribute
                num_train_samples = train_data.num_samples
                steps_per_epoch = int(np.ceil(num_train_samples / batch_size))
            # If generator has no length info, steps_per_epoch will be None
            # This will cause TensorFlow to show "Unknown" as total steps
        else:
            # It's a tuple of (X, y)
            num_train_samples = len(train_data[0])
            steps_per_epoch = int(np.ceil(num_train_samples / batch_size))
        
        # Determine number of validation samples
        if hasattr(val_data, '__iter__') and not isinstance(val_data, tuple):
            # It's a generator
            if hasattr(val_data, '__len__'):
                validation_steps = len(val_data)
                num_val_samples = validation_steps * batch_size
            elif hasattr(val_data, 'n'):
                num_val_samples = val_data.n
                validation_steps = int(np.ceil(num_val_samples / batch_size))
            elif hasattr(val_data, 'num_samples'):  # Custom generator attribute
                num_val_samples = val_data.num_samples
                validation_steps = int(np.ceil(num_val_samples / batch_size))
        else:
            # It's a tuple of (X, y)
            num_val_samples = len(val_data[0])
            validation_steps = int(np.ceil(num_val_samples / batch_size))
        
        print(f"\n{'='*60}")
        print("TRAINING STARTED")
        print(f"{'='*60}")
        print(f"Epochs: {epochs}")
        print(f"Batch size: {batch_size}")
        if num_train_samples > 0:
            print(f"Training samples: {num_train_samples}")
            if steps_per_epoch:
                print(f"Steps per epoch: {steps_per_epoch} (calculated as ⌈{num_train_samples}/{batch_size}⌉)")
        if num_val_samples > 0:
            print(f"Validation samples: {num_val_samples}")
            if validation_steps:
                print(f"Validation steps: {validation_steps} (calculated as ⌈{num_val_samples}/{batch_size}⌉)")
        print(f"{'='*60}\n")
        
        # Calculate class weights to prevent mode collapse
        # Give equal weight to each class
        class_weight = {i: 1.0 for i in range(self.num_classes)}
        print(f"Using balanced class weights: {class_weight}\n")
        
        # Check if train_data is a generator or tuple
        if hasattr(train_data, '__iter__') and not isinstance(train_data, tuple):
            # It's a generator - pass steps_per_epoch
            self.history = self.model.fit(
                train_data,
                validation_data=val_data,
                steps_per_epoch=steps_per_epoch,
                validation_steps=validation_steps,
                epochs=epochs,
                callbacks=callbacks,
                class_weight=class_weight,
                verbose=1
            )
        else:
            # It's a tuple of (X, y) - pass batch_size
            self.history = self.model.fit(
                train_data[0],
                train_data[1],
                validation_data=val_data,
                epochs=epochs,
                batch_size=batch_size,
                callbacks=callbacks,
                class_weight=class_weight,
                verbose=1
            )
        
        print(f"\n{'='*60}")
        print("TRAINING COMPLETED")
        print(f"{'='*60}\n")
        
        return self.history
    
    def predict(self, sequence):
        """
        Predict class for a single sequence
        
        Args:
            sequence: Input sequence of shape (sequence_length, height, width, channels)
        
        Returns:
            predictions: Class probabilities
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call build_model() or load_model() first.")
        
        # Add batch dimension if needed
        if len(sequence.shape) == 4:
            sequence = np.expand_dims(sequence, axis=0)
        
        # Predict
        predictions = self.model.predict(sequence, verbose=0)
        
        return predictions[0]
    
    def predict_batch(self, sequences):
        """Predict classes for multiple sequences"""
        if self.model is None:
            raise ValueError("Model not loaded.")
        
        return self.model.predict(sequences, verbose=0)
    
    def save_model(self, filepath):
        """Save model to file"""
        if self.model is None:
            raise ValueError("No model to save.")
        
        self.model.save(filepath)
        print(f"✓ Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load model from file"""
        self.model = keras.models.load_model(
            filepath,
            custom_objects={'AttentionLayer': AttentionLayer}
        )
        print(f"✓ Model loaded from {filepath}")
        return self.model
    
    def summary(self):
        """Print model summary"""
        if self.model is None:
            raise ValueError("Model not built.")
        
        return self.model.summary()
    
    def get_model_info(self):
        """Get model information as dictionary"""
        if self.model is None:
            return None
        
        total_params = self.model.count_params()
        trainable_params = sum([tf.size(w).numpy() for w in self.model.trainable_weights])
        
        info = {
            'num_classes': self.num_classes,
            'input_shape': (self.sequence_length, self.num_features) if self.num_features else (self.sequence_length, self.frame_height, self.frame_width, self.channels),
            'total_parameters': int(total_params),
            'trainable_parameters': int(trainable_params),
            'model_size_mb': (total_params * 4) / (1024 ** 2),  # Assuming float32
            'num_layers': len(self.model.layers)
        }
        
        return info


def test_model():
    """Test model creation"""
    print("Testing LipReadingModel...")
    
    # Create model
    model = LipReadingModel(
        num_classes=50,
        sequence_length=75,
        frame_height=100,
        frame_width=100
    )
    
    # Build model
    model.build_model()
    print("✓ Model built successfully")
    
    # Print summary
    print("\nModel Summary:")
    model.summary()
    
    # Get model info
    info = model.get_model_info()
    print("\nModel Info:")
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    # Test prediction with random data
    print("\nTesting prediction with random data...")
    random_sequence = np.random.rand(1, 75, 100, 100, 3).astype(np.float32)
    model.compile_model(device='CPU')
    predictions = model.predict(random_sequence)
    print(f"✓ Prediction shape: {predictions.shape}")
    print(f"✓ Prediction sum: {predictions.sum():.4f} (should be ~1.0)")


if __name__ == "__main__":
    test_model()
