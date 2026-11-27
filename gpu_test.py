
import torch
import time

print("GPU:", torch.cuda.get_device_name(0))

# Create random tensors directly on the GPU
a = torch.randn(3000, 3000, device="cuda")
b = torch.randn(3000, 3000, device="cuda")

# Measure matrix multiplication
torch.cuda.synchronize()
start = time.time()

c = torch.matmul(a, b)

torch.cuda.synchronize()
end = time.time()

print("Tensor device:", c.device)
print("Output shape:", c.shape)
print("Execution time:", round(end - start, 4), "seconds")
print("GPU memory allocated:",
      round(torch.cuda.memory_allocated() / 1024**3, 2), "GB")

print("\nGPU computation successful!")
