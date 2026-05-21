"""
Test Kannada video detection
"""
from pathlib import Path

print("Testing Kannada directory scanning...")
kannada_dir = Path('./data/videos/kannada')

print(f"\nKannada directory exists: {kannada_dir.exists()}")

subdirs = [d for d in kannada_dir.iterdir() if d.is_dir()]
print(f"Found {len(subdirs)} subdirectories")

for word_dir in subdirs:
    try:
        word = word_dir.name
        videos = list(word_dir.glob('*.mp4'))
        print(f"\nWord folder: {repr(word)}")  # Use repr to show Unicode safely
        print(f"  Videos: {len(videos)}")
        
        if videos:
            print(f"  Sample: {videos[0].name}")
            
            # Test label creation
            label = f"kannada_{word}"
            print(f"  Label would be: {repr(label)}")
    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback
        traceback.print_exc()
