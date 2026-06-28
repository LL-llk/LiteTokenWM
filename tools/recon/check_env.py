#!/usr/bin/env python3
"""Check local dependencies for RECON DINOv2 encoding."""

from __future__ import annotations

import argparse
import platform


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-dinov2", action="store_true")
    parser.add_argument("--model-name", default="dinov2_vits14")
    args = parser.parse_args()

    print(f"Python: {platform.python_version()}")
    try:
        import numpy as np
        print(f"numpy: {np.__version__}")
    except ImportError as exc:
        print(f"numpy: missing ({exc})")
    try:
        from PIL import Image
        print(f"PIL: {Image.__version__}")
    except ImportError as exc:
        print(f"PIL: missing ({exc})")
    try:
        import tqdm
        print(f"tqdm: {tqdm.__version__}")
    except ImportError as exc:
        print(f"tqdm: missing ({exc})")

    try:
        import torch
        import torchvision
    except ImportError as exc:
        print(f"torch/torchvision: missing ({exc})")
        print("selected device: unavailable")
        return

    print(f"torch: {torch.__version__}")
    print(f"torchvision: {torchvision.__version__}")
    if torch.cuda.is_available():
        device = "cuda"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"selected device: {device}")

    if args.check_dinov2:
        try:
            model = torch.hub.load("facebookresearch/dinov2", args.model_name)
            model.eval()
            print(f"DINOv2 load: ok ({args.model_name})")
        except Exception as exc:  # noqa: BLE001 - environment diagnostic should not mask reason.
            print(f"DINOv2 load: failed ({exc})")


if __name__ == "__main__":
    main()
