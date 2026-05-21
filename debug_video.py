"""
Debug video processing to see what's failing
"""
import cv2
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from preprocessor import VideoPreprocessor

# Initialize preprocessor
preprocessor = VideoPreprocessor(shape_predictor_path=None, augment=False)

# Try to process one video
video_path = "data/videos/english/bob/bob_001_20251107_135443.mp4"

print(f"Testing video: {video_path}")
print("="*60)

# Open video
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("ERROR: Cannot open video")
    exit(1)

# Get video properties
fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print(f"Video Properties:")
print(f"  FPS: {fps}")
print(f"  Frames: {frame_count}")
print(f"  Resolution: {width}x{height}")
print()

# Read first few frames
for i in range(min(5, frame_count)):
    ret, frame = cap.read()
    if not ret:
        print(f"Frame {i}: Failed to read")
        break
    
    print(f"Frame {i}: {frame.shape}")
    
    # Try to detect face
    try:
        lip_features, lip_position = preprocessor._process_frame_complete(frame, None)
        if lip_features is not None:
            print(f"  ✓ Detected lips, features: {lip_features.shape}")
        else:
            print(f"  ❌ No lips detected")
    except Exception as e:
        print(f"  ❌ Error: {e}")

cap.release()
