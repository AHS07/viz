"""Print Python and CUDA versions and verify the environment is ready."""

from __future__ import annotations

import sys


def main() -> None:
    print(f"Python: {sys.version}")

    try:
        import torch

        cuda_available = torch.cuda.is_available()
        print(f"PyTorch: {torch.__version__}")
        print(f"CUDA available: {cuda_available}")
        if cuda_available:
            print(f"CUDA version: {torch.version.cuda}")
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"VRAM: {vram_gb:.1f} GB")
        else:
            print("CUDA not available - running on CPU")
    except ImportError:
        print("PyTorch not installed")


if __name__ == "__main__":
    main()
