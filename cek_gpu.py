import torch
import sys

print(f"Python Version: {sys.version}")
print(f"PyTorch Version: {torch.__version__}")
print("-" * 30)

# Cek CUDA
is_cuda = torch.cuda.is_available()
print(f"🔥 CUDA Available: {is_cuda}")

if is_cuda:
    print(f"🟢 GPU Name: {torch.cuda.get_device_name(0)}")
    print(f"🚀 CUDA Version: {torch.version.cuda}")
    print(f"📦 cuDNN Version: {torch.backends.cudnn.version()}")
else:
    print("❌ PyTorch berjalan di CPU (Sangat Lambat untuk AI)")
    