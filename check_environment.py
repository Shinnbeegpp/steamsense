
import sys
import torch
import pandas as pd
import transformers

print("===== STEAMSENSE ENVIRONMENT CHECK =====")

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("Pandas:", pd.__version__)

print("\n===== GPU INFORMATION =====")

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA version:", torch.version.cuda)
    print(
        "GPU memory:",
        round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        "GB"
    )

    x = torch.rand(1000, 1000, device="cuda")
    print("GPU tensor test:", x.device)
else:
    print("WARNING: PyTorch cannot access your NVIDIA GPU.")

print("\n===== ENVIRONMENT CHECK COMPLETE =====")
