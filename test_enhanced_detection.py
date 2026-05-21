"""
Test Enhanced Landmark Detection and Lip Movement Tracking

This script tests the improvements made to MediaPipe landmark detection:
1. Refine landmarks enabled (better lip accuracy)
2. Lower detection confidence (0.3 vs 0.5)
3. Temporal landmark smoothing (reduces jitter)
4. Lip velocity tracking
5. Mouth openness tracking
"""

import os
import sys
import numpy as np
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from preprocessor import VideoPreprocessor

def test_enhanced_detection(language='english', word='bob', num_samples=3):
    """
    Test enhanced detection on sample videos
    
    Args:
        language: Language to test
        word: Word to test
        num_samples: Number of videos to process
    """
    print("="*60)
    print("ENHANCED LANDMARK DETECTION TEST")
    print("="*60)
    
    # Initialize preprocessor (shape_predictor_path can be None when using MediaPipe)
    preprocessor = VideoPreprocessor(shape_predictor_path=None, augment=False)
    
    print(f"\nMediaPipe Configuration:")
    print(f"  - Refine Landmarks: True")
    print(f"  - Detection Confidence: 0.3")
    print(f"  - Tracking Confidence: 0.3")
    print(f"  - Landmark Smoothing Window: {preprocessor.landmark_smoothing_window}")
    
    # Find video files
    data_dir = Path('data') / 'videos' / language / word
    if not data_dir.exists():
        print(f"\nError: Data directory not found: {data_dir}")
        return
    
    video_files = list(data_dir.glob('*.mp4'))[:num_samples]
    
    if len(video_files) == 0:
        print(f"\nError: No video files found in {data_dir}")
        return
    
    print(f"\nProcessing {len(video_files)} videos from: {word}")
    print("-"*60)
    
    results = []
    
    for i, video_path in enumerate(video_files, 1):
        print(f"\n[{i}/{len(video_files)}] {video_path.name}")
        
        try:
            # Process video with enhanced detection
            features = preprocessor.process_video(str(video_path))
            
            if features is None:
                print("  ❌ Failed to extract features")
                continue
            
            # Get tracking metrics
            velocity_history = list(preprocessor.lip_velocity_history)
            openness_history = list(preprocessor.mouth_openness_history)
            
            # Calculate statistics
            avg_velocity = np.mean(velocity_history) if velocity_history else 0
            max_velocity = np.max(velocity_history) if velocity_history else 0
            avg_openness = np.mean(openness_history) if openness_history else 0
            max_openness = np.max(openness_history) if openness_history else 0
            
            print(f"  ✓ Features shape: {features.shape}")
            print(f"  📊 Lip Movement:")
            print(f"     - Avg Velocity: {avg_velocity:.6f}")
            print(f"     - Max Velocity: {max_velocity:.6f}")
            print(f"  📊 Mouth Openness:")
            print(f"     - Avg Openness: {avg_openness:.6f}")
            print(f"     - Max Openness: {max_openness:.6f}")
            
            results.append({
                'video': video_path.name,
                'features_shape': features.shape,
                'avg_velocity': avg_velocity,
                'max_velocity': max_velocity,
                'avg_openness': avg_openness,
                'max_openness': max_openness,
                'success': True
            })
            
        except Exception as e:
            print(f"  ❌ Error: {str(e)}")
            results.append({
                'video': video_path.name,
                'success': False,
                'error': str(e)
            })
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    successful = [r for r in results if r['success']]
    failed = [r for r in results if not r['success']]
    
    print(f"\nProcessed: {len(successful)}/{len(results)} videos successfully")
    
    if successful:
        avg_velocities = [r['avg_velocity'] for r in successful]
        avg_openness = [r['avg_openness'] for r in successful]
        
        print(f"\nOverall Statistics:")
        print(f"  Lip Velocity:")
        print(f"    - Mean: {np.mean(avg_velocities):.6f}")
        print(f"    - Std:  {np.std(avg_velocities):.6f}")
        print(f"  Mouth Openness:")
        print(f"    - Mean: {np.mean(avg_openness):.6f}")
        print(f"    - Std:  {np.std(avg_openness):.6f}")
    
    if failed:
        print(f"\n⚠️  Failed Videos: {len(failed)}")
        for r in failed:
            print(f"  - {r['video']}: {r['error']}")
    
    print("\n" + "="*60)
    print("✓ Enhanced detection test complete!")
    print("="*60)
    
    return results

def compare_words(language='english', word1='bob', word2='family', num_samples=3):
    """
    Compare enhanced feature extraction between two words
    
    This should show improved separability with enhanced detection
    """
    print("\n" + "="*60)
    print("WORD COMPARISON WITH ENHANCED DETECTION")
    print("="*60)
    
    results_word1 = []
    results_word2 = []
    
    preprocessor = VideoPreprocessor(shape_predictor_path=None, augment=False)
    
    # Process word 1
    print(f"\nProcessing '{word1}'...")
    data_dir1 = Path('data') / 'videos' / language / word1
    if data_dir1.exists():
        video_files1 = list(data_dir1.glob('*.mp4'))[:num_samples]
        for video_path in video_files1:
            features = preprocessor.process_video(str(video_path))
            if features is not None:
                results_word1.append(features)
    
    # Process word 2
    print(f"Processing '{word2}'...")
    data_dir2 = Path('data') / 'videos' / language / word2
    if data_dir2.exists():
        video_files2 = list(data_dir2.glob('*.mp4'))[:num_samples]
        for video_path in video_files2:
            features = preprocessor.process_video(str(video_path))
            if features is not None:
                results_word2.append(features)
    
    if not results_word1 or not results_word2:
        print("Error: Could not process videos for both words")
        return
    
    # Calculate separability
    mean1 = np.mean([np.mean(f) for f in results_word1])
    mean2 = np.mean([np.mean(f) for f in results_word2])
    std1 = np.mean([np.std(f) for f in results_word1])
    std2 = np.mean([np.std(f) for f in results_word2])
    
    mean_diff = abs(mean1 - mean2)
    pooled_std = np.sqrt((std1**2 + std2**2) / 2)
    separability_ratio = mean_diff / pooled_std if pooled_std > 0 else 0
    
    print(f"\nSeparability Analysis:")
    print(f"  {word1}:")
    print(f"    - Mean: {mean1:.6f}")
    print(f"    - Std:  {std1:.6f}")
    print(f"  {word2}:")
    print(f"    - Mean: {mean2:.6f}")
    print(f"    - Std:  {std2:.6f}")
    print(f"\n  Separability Metrics:")
    print(f"    - Mean Difference: {mean_diff:.6f}")
    print(f"    - Pooled Std: {pooled_std:.6f}")
    print(f"    - Separability Ratio: {separability_ratio:.4f}")
    
    print(f"\n  Previous Ratio (before enhancements): 1.416")
    print(f"  Current Ratio (with enhancements):    {separability_ratio:.4f}")
    
    if separability_ratio > 1.416:
        print(f"\n  ✓ IMPROVED! (+{((separability_ratio/1.416 - 1)*100):.1f}%)")
    else:
        print(f"\n  ⚠️  Need more samples or different words")
    
    return separability_ratio

if __name__ == '__main__':
    # Test enhanced detection on English "bob"
    print("\n" + "="*60)
    print("TEST 1: Enhanced Detection on 'bob'")
    print("="*60)
    test_enhanced_detection(language='english', word='bob', num_samples=3)
    
    # Compare bob vs family with enhanced detection
    print("\n\n" + "="*60)
    print("TEST 2: Separability Comparison")
    print("="*60)
    compare_words(language='english', word1='bob', word2='family', num_samples=3)
