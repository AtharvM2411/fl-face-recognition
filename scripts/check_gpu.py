import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA runtime:", torch.version.cuda)

    x = torch.randn(2048, 2048, device="cuda")
    y = x @ x
    print("GPU test passed:", y.shape)
else:
    print("GPU unavailable; training will use CPU.")