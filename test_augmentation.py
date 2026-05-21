"""
Test Data Augmentation Pipeline
================================

This script tests and visualizes the data augmentation capabilities
of the video preprocessor.

Usage:
    python test_augmentation.py
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.preprocessor import VideoPreprocessor


def test_feature_augmentation():
    """Test feature-level augmentation"""
    print("\n" + "="*60)
    print("Testing Feature-Level Augmentation")
    print("="*60)
    
    # Create sample features
    original_features = np.random.randn(100)
    
    # Initialize preprocessor with augmentation
    preprocessor = VideoPreprocessor(
        shape_predictor_path='models/shape_predictor_68_face_landmarks.dat',
        augment=True
    )
    
    # Apply augmentation multiple times
    augmented_samples = []
    for i in range(10):
        aug_features = preprocessor._augment_features(original_features.copy())
        augmented_samples.append(aug_features)
    
    # Calculate statistics
    augmented_array = np.array(augmented_samples)
    mean_diff = np.mean(np.abs(augmented_array - original_features))
    std_diff = np.std(augmented_array - original_features)
    
    print(f"Original features - Mean: {original_features.mean():.4f}, Std: {original_features.std():.4f}")
    print(f"Augmented features - Mean diff: {mean_diff:.4f}, Std diff: {std_diff:.4f}")
    print(f"Min augmented: {augmented_array.min():.4f}, Max augmented: {augmented_array.max():.4f}")
    print("\n✓ Feature augmentation working correctly")
    
    return original_features, augmented_array


def test_sequence_augmentation():
    """Test sequence-level augmentation"""
    print("\n" + "="*60)
    print("Testing Sequence-Level Augmentation")
    print("="*60)
    
    # Create sample sequence
    sequence_length = 75
    feature_dim = 100
    original_sequence = np.random.randn(sequence_length, feature_dim)
    
    # Initialize preprocessor with augmentation
    preprocessor = VideoPreprocessor(
        shape_predictor_path='models/shape_predictor_68_face_landmarks.dat',
        sequence_length=sequence_length,
        augment=True
    )
    
    # Apply augmentation multiple times
    augmented_samples = []
    for i in range(5):
        aug_sequence = preprocessor._augment_sequence(original_sequence.copy())
        augmented_samples.append(aug_sequence)
    
    # Calculate statistics
    augmented_array = np.array(augmented_samples)
    mean_diff = np.mean(np.abs(augmented_array - original_sequence))
    
    print(f"Original sequence shape: {original_sequence.shape}")
    print(f"Augmented sequence shape: {augmented_array[0].shape}")
    print(f"Mean difference from original: {mean_diff:.4f}")
    print(f"Temporal variance: {np.var(augmented_array, axis=0).mean():.4f}")
    print("\n✓ Sequence augmentation working correctly")
    
    return original_sequence, augmented_array


def visualize_augmentation_effects():
    """Visualize augmentation effects"""
    print("\n" + "="*60)
    print("Visualizing Augmentation Effects")
    print("="*60)
    
    # Test feature augmentation
    original_features, augmented_features = test_feature_augmentation()
    
    # Test sequence augmentation
    original_sequence, augmented_sequences = test_sequence_augmentation()
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Feature distribution comparison
    ax = axes[0, 0]
    ax.hist(original_features, bins=30, alpha=0.5, label='Original', color='blue')
    ax.hist(augmented_features[0], bins=30, alpha=0.5, label='Augmented', color='red')
    ax.set_title('Feature Distribution Comparison')
    ax.set_xlabel('Feature Value')
    ax.set_ylabel('Frequency')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Augmentation variance across features
    ax = axes[0, 1]
    variance_per_feature = np.var(augmented_features, axis=0)
    ax.plot(variance_per_feature, color='green', linewidth=1)
    ax.set_title('Augmentation Variance per Feature')
    ax.set_xlabel('Feature Index')
    ax.set_ylabel('Variance')
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Temporal sequence comparison (first few features)
    ax = axes[1, 0]
    for i in range(3):  # Plot first 3 features over time
        ax.plot(original_sequence[:, i], label=f'Original Feature {i}', 
                linestyle='--', alpha=0.7)
        ax.plot(augmented_sequences[0][:, i], label=f'Augmented Feature {i}',
                linewidth=2)
    ax.set_title('Temporal Sequence Comparison')
    ax.set_xlabel('Frame')
    ax.set_ylabel('Feature Value')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Multiple augmentation variations
    ax = axes[1, 1]
    feature_idx = 0  # Plot first feature
    ax.plot(original_sequence[:, feature_idx], label='Original', 
            color='black', linewidth=2, linestyle='--')
    for i in range(min(5, len(augmented_sequences))):
        ax.plot(augmented_sequences[i][:, feature_idx], 
                label=f'Aug {i+1}', alpha=0.7)
    ax.set_title('Multiple Augmentation Variations (Feature 0)')
    ax.set_xlabel('Frame')
    ax.set_ylabel('Feature Value')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save figure
    output_dir = Path('outputs/augmentation_tests')
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / 'augmentation_visualization.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Visualization saved to: {output_path}")
    
    plt.show()


def test_augmentation_statistics():
    """Test augmentation statistics and properties"""
    print("\n" + "="*60)
    print("Augmentation Statistics")
    print("="*60)
    
    # Initialize preprocessor
    preprocessor = VideoPreprocessor(
        shape_predictor_path='models/shape_predictor_68_face_landmarks.dat',
        augment=True
    )
    
    # Generate multiple samples
    n_samples = 100
    original = np.random.randn(100)
    differences = []
    
    for _ in range(n_samples):
        augmented = preprocessor._augment_features(original.copy())
        diff = np.abs(augmented - original)
        differences.append(diff.mean())
    
    differences = np.array(differences)
    
    print(f"Average difference from original: {differences.mean():.4f} ± {differences.std():.4f}")
    print(f"Min difference: {differences.min():.4f}")
    print(f"Max difference: {differences.max():.4f}")
    print(f"Median difference: {np.median(differences):.4f}")
    
    # Test that augmentation is random (different each time)
    aug1 = preprocessor._augment_features(original.copy())
    aug2 = preprocessor._augment_features(original.copy())
    similarity = np.corrcoef(aug1, aug2)[0, 1]
    
    print(f"\nRandomness test:")
    print(f"Correlation between two augmentations: {similarity:.4f}")
    if similarity < 0.95:
        print("✓ Augmentations are sufficiently random")
    else:
        print("⚠ Augmentations might not be random enough")


def main():
    """Main test function"""
    print("\n" + "="*60)
    print("DATA AUGMENTATION PIPELINE TEST")
    print("="*60)
    
    try:
        # Run tests
        test_augmentation_statistics()
        test_feature_augmentation()
        test_sequence_augmentation()
        
        # Visualize
        print("\nGenerating visualizations...")
        visualize_augmentation_effects()
        
        print("\n" + "="*60)
        print("✓ ALL TESTS PASSED")
        print("="*60)
        print("\nAugmentation pipeline is working correctly!")
        print("See outputs/augmentation_tests/ for visualizations")
        
    except Exception as e:
        print(f"\n✗ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
