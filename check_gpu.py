"""
Check if GPU is available and being used by TensorFlow
"""
import tensorflow as tf
import os

print("="*70)
print("GPU AVAILABILITY CHECK")
print("="*70)

# Check TensorFlow version
print(f"\nTensorFlow version: {tf.__version__}")

# Check if GPU is available
print(f"\n🔍 GPU Detection:")
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"  ✅ {len(gpus)} GPU(s) detected:")
    for i, gpu in enumerate(gpus):
        print(f"     GPU {i}: {gpu}")
        
        # Get GPU details
        try:
            gpu_details = tf.config.experimental.get_device_details(gpu)
            print(f"        Device name: {gpu_details.get('device_name', 'Unknown')}")
        except:
            pass
    
    # Check memory growth setting
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"\n  ✅ GPU memory growth enabled")
    except RuntimeError as e:
        print(f"\n  ⚠️  Memory growth setting: {e}")
else:
    print(f"  ❌ No GPU detected!")
    print(f"  TensorFlow will use CPU only (very slow)")

# Check CUDA availability
print(f"\n🔍 CUDA Check:")
print(f"  Built with CUDA: {tf.test.is_built_with_cuda()}")
print(f"  GPU available: {tf.test.is_gpu_available()}")

# Test GPU with a simple operation
print(f"\n🧪 Testing GPU with simple operation...")
try:
    with tf.device('/GPU:0'):
        a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
        b = tf.constant([[1.0, 2.0], [3.0, 4.0]])
        c = tf.matmul(a, b)
    print(f"  ✅ GPU computation successful!")
    print(f"  Result placed on: {c.device}")
except Exception as e:
    print(f"  ❌ GPU computation failed: {e}")

# Check environment variables
print(f"\n🔍 Environment Variables:")
cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES', 'Not set')
print(f"  CUDA_VISIBLE_DEVICES: {cuda_visible}")

# List all devices
print(f"\n📋 All Available Devices:")
from tensorflow.python.client import device_lib
local_devices = device_lib.list_local_devices()
for device in local_devices:
    print(f"  {device.device_type}: {device.name}")
    if device.device_type == 'GPU':
        print(f"     Memory: {device.memory_limit / (1024**3):.2f} GB")

print("\n" + "="*70)
print("RECOMMENDATION")
print("="*70)

if gpus and tf.test.is_gpu_available():
    print("\n✅ GPU IS AVAILABLE AND WORKING!")
    print("   Training should use GPU automatically.")
    print("\n   During training, you should see:")
    print("   - 'Created device /job:localhost/replica:0/task:0/device:GPU:0'")
    print("   - Much faster training speed (seconds per epoch)")
else:
    print("\n❌ GPU NOT AVAILABLE!")
    print("\n   Possible issues:")
    print("   1. CUDA/cuDNN not installed correctly")
    print("   2. TensorFlow not built with GPU support")
    print("   3. GPU drivers outdated")
    print("\n   Solutions:")
    print("   - Reinstall: pip install tensorflow-gpu==2.6.0")
    print("   - Check CUDA version matches TensorFlow requirements")
    print("   - Update NVIDIA drivers")

print("\n" + "="*70)
