"""Check PyTorch installation and CUDA GPU availability."""

import torch


def main() -> None:
    """Print PyTorch version, CUDA status, and GPU device name."""
    print(f"PyTorch version: {torch.__version__}")
    cuda_available = torch.cuda.is_available()
    print(f"CUDA available:  {cuda_available}")

    if cuda_available:
        device_count = torch.cuda.device_count()
        print(f"GPU count:       {device_count}")
        for idx in range(device_count):
            print(f"GPU {idx} name:      {torch.cuda.get_device_name(idx)}")
    else:
        print("GPU name:        None (running on CPU)")


if __name__ == "__main__":
    main()
