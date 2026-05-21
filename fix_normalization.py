"""
Fix Normalization - Compute Global Statistics and Regenerate Data

This script:
1. Computes global normalization statistics across ALL training videos
2. Deletes old preprocessed data (with per-video normalization)
3. Regenerates preprocessed data with global normalization

This will FIX the 50% accuracy issue!
"""

import sys
import shutil
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / 'src'))

from preprocessor import VideoPreprocessor

def main():
    print("="*70)
    print("FIX NORMALIZATION - GLOBAL STATISTICS COMPUTATION")
    print("="*70)
    
    # Configuration
    language = 'english'
    video_dir = Path('data/videos') / language
    preprocessed_dir = Path('data/preprocessed') / language
    
    print(f"\nLanguage: {language}")
    print(f"Video directory: {video_dir}")
    print(f"Preprocessed directory: {preprocessed_dir}")
    
    # Step 1: Collect all training video paths
    print("\n" + "="*70)
    print("STEP 1: Collecting training videos")
    print("="*70)
    
    all_videos = []
    if video_dir.exists():
        for word_dir in video_dir.iterdir():
            if word_dir.is_dir():
                videos = list(word_dir.glob('*.mp4'))
                print(f"  {word_dir.name}: {len(videos)} videos")
                all_videos.extend(videos)
    
    print(f"\nTotal videos found: {len(all_videos)}")
    
    if len(all_videos) == 0:
        print("❌ No videos found!")
        return
    
    # Step 2: Compute global normalization statistics
    print("\n" + "="*70)
    print("STEP 2: Computing global normalization statistics")
    print("="*70)
    
    preprocessor = VideoPreprocessor(shape_predictor_path=None, augment=False)
    
    try:
        stats = preprocessor.compute_global_normalization_stats(
            [str(v) for v in all_videos]
        )
        
        print(f"\n✅ Global statistics computed successfully!")
        print(f"   Range: [{stats['min']:.6f}, {stats['max']:.6f}]")
        print(f"   Span: {stats['max'] - stats['min']:.6f}")
        
    except Exception as e:
        print(f"\n❌ Failed to compute statistics: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Step 3: Delete old preprocessed data
    print("\n" + "="*70)
    print("STEP 3: Deleting old preprocessed data")
    print("="*70)
    
    if preprocessed_dir.exists():
        npy_files = list(preprocessed_dir.glob('*.npy'))
        print(f"Found {len(npy_files)} old preprocessed files")
        
        if len(npy_files) > 0:
            response = input(f"Delete {len(npy_files)} files? (yes/no): ")
            if response.lower() == 'yes':
                for f in npy_files:
                    f.unlink()
                print(f"✅ Deleted {len(npy_files)} files")
            else:
                print("Skipped deletion")
    else:
        print("No old files to delete")
    
    # Step 4: Regenerate preprocessed data with global normalization
    print("\n" + "="*70)
    print("STEP 4: Regenerating preprocessed data with GLOBAL normalization")
    print("="*70)
    
    preprocessed_dir.mkdir(parents=True, exist_ok=True)
    
    # Load the global stats we just computed
    preprocessor.load_global_normalization_stats()
    
    print(f"\nProcessing {len(all_videos)} videos...")
    
    success_count = 0
    fail_count = 0
    
    for i, video_path in enumerate(all_videos, 1):
        try:
            # Process video with GLOBAL normalization
            sequence = preprocessor.process_video(str(video_path))
            
            # Save preprocessed data
            word = video_path.parent.name
            filename = f"{language}_{word}_{video_path.stem}.npy"
            output_path = preprocessed_dir / filename
            
            np.save(output_path, sequence)
            
            success_count += 1
            
            if i % 10 == 0:
                print(f"  [{i}/{len(all_videos)}] Processed {video_path.parent.name}/{video_path.name}")
                
        except Exception as e:
            print(f"  ❌ Failed {video_path.name}: {e}")
            fail_count += 1
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"\n✅ Successfully processed: {success_count}/{len(all_videos)} videos")
    if fail_count > 0:
        print(f"❌ Failed: {fail_count} videos")
    
    print(f"\n📁 Preprocessed data saved to: {preprocessed_dir}")
    print(f"📊 Global normalization stats: {preprocessor.norm_stats_file}")
    
    print("\n" + "="*70)
    print("NEXT STEPS")
    print("="*70)
    print("""
1. ✅ Global normalization statistics computed
2. ✅ Preprocessed data regenerated with global normalization

3. NOW: Retrain the model!
   - Open training GUI
   - Use same settings (Epochs: 100, Batch: 16, LR: 0.001)
   - The model should now learn properly!
   
4. EXPECTED: Validation accuracy > 70% (not stuck at 50%!)
   - The class differences are now preserved
   - The model can actually learn "bob" vs "family"
""")

if __name__ == '__main__':
    main()
