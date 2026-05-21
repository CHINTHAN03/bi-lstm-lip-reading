"""
Check quality of training videos
"""
import cv2
from pathlib import Path
import numpy as np

kannada_dir = Path('data/videos/kannada')

print("\n" + "="*70)
print("VIDEO QUALITY CHECK - KANNADA")
print("="*70 + "\n")

for word_dir in sorted(kannada_dir.iterdir()):
    if word_dir.is_dir() and word_dir.name != '.gitkeep':
        print(f"\n📁 Checking: {word_dir.name}")
        videos = list(word_dir.glob('*.mp4')) + list(word_dir.glob('*.avi'))
        print(f"   Found {len(videos)} videos")
        
        if len(videos) > 0:
            # Check first video
            sample_video = str(videos[0])
            cap = cv2.VideoCapture(sample_video)
            
            if cap.isOpened():
                fps = cap.get(cv2.CAP_PROP_FPS)
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                duration = frame_count / fps if fps > 0 else 0
                
                print(f"   Sample video: {videos[0].name}")
                print(f"   Resolution: {width}x{height}")
                print(f"   FPS: {fps:.1f}")
                print(f"   Duration: {duration:.2f}s")
                print(f"   Frames: {frame_count}")
                
                # Read a frame to check quality
                ret, frame = cap.read()
                if ret:
                    brightness = np.mean(frame)
                    print(f"   Brightness: {brightness:.1f}/255")
                    
                    if brightness < 50:
                        print(f"   ⚠️  Too dark! Increase lighting")
                    elif brightness > 200:
                        print(f"   ⚠️  Too bright! Reduce exposure")
                    else:
                        print(f"   ✓ Brightness looks good")
                
                cap.release()
            else:
                print(f"   ✗ Cannot open video!")

print("\n" + "="*70)
print("RECOMMENDATIONS")
print("="*70)
print("For best results, videos should have:")
print("  ✓ Clear face visibility")
print("  ✓ Good lighting (brightness 80-180)")
print("  ✓ At least 2-3 seconds duration")
print("  ✓ Face looking directly at camera")
print("  ✓ Lips clearly visible (no obstructions)")
print("  ✓ Consistent background")
print("="*70 + "\n")
