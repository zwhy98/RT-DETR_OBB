"""Convenience CLI for launching RT-DETR (including OBB) training within this repository."""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

# Filter PyTorch grid_sampler warning
warnings.filterwarnings('ignore', message='.*grid_sampler_2d_backward_cuda.*')

REPO_ROOT = Path(__file__).resolve().parents[2]
# IMPORTANT: Insert repo root at the beginning of sys.path to prioritize local ultralytics over system-installed
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Verify we're using the local ultralytics, not system-installed version
import ultralytics
if not str(REPO_ROOT) in str(Path(ultralytics.__file__).parent.parent):
    print(f"[WARNING] Using system ultralytics from {ultralytics.__file__}")
    print(f"[WARNING] Expected local ultralytics from {REPO_ROOT / 'ultralytics'}")
    print(f"[WARNING] Consider running: pip uninstall ultralytics -y")
    sys.path.insert(0, str(REPO_ROOT))  # Try again with higher priority

from ultralytics import RTDETR, settings

# Enable TensorBoard logging
settings.update({"tensorboard": True})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RT-DETR with OBB support.")
    parser.add_argument(
        "--model",
        default="ultralytics/ultralytics/cfg/models/rt-detr/rtdetr-l-obb.yaml",
        help="Path to model YAML or weights file.",
    )
    parser.add_argument(
        "--data",
        default="ultralytics/ultralytics/data.yaml",
        help="Dataset YAML describing the OBB task.",
    )
    parser.add_argument(
        "--weights",
        help="Optional pretrained weights to load before training (NOT recommended when nc differs).",
    )
    parser.add_argument("--epochs", type=int, default=80, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size per device.")
    parser.add_argument("--workers", type=int, default=8, help="Number of dataloader workers.")
    parser.add_argument("--device", default="0", help="Comma separated GPU indices or 'cpu'.")
    parser.add_argument("--optimizer", default="AdamW", help="Optimizer to use.")
    parser.add_argument("--lr0", type=float, default=1e-4, help="Initial learning rate.")
    parser.add_argument(
        "--amp", action="store_true", default=False, help="Enable automatic mixed precision (default: False to avoid NaN on small datasets)."
    )
    parser.add_argument("--patience", type=int, default=30, help="Early stopping patience.")
    parser.add_argument("--resume", action="store_true", default=False, help="Resume training from last checkpoint (default: False).")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose training logs.")
    return parser.parse_args()


def resolve_path(path_str: str | None) -> str | None:
    if path_str is None:
        return None
    path = Path(path_str)
    if not path.is_absolute():
        path = (REPO_ROOT / path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return str(path)


def main() -> None:
    args = parse_args()

    model_path = resolve_path(args.model)
    data_path = resolve_path(args.data)
    weights_path = resolve_path(args.weights) if args.weights else None

    model = RTDETR(model_path if model_path is not None else args.model)

    if weights_path:
        model.load(weights_path)

    train_kwargs = {
        "data": data_path if data_path is not None else args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "device": args.device,
        "optimizer": args.optimizer,
        "lr0": args.lr0,
        "amp": args.amp,
        "patience": args.patience,
        "resume": args.resume,
        "verbose": args.verbose,
    }
    train_kwargs = {k: v for k, v in train_kwargs.items() if v is not None}

    model.train(**train_kwargs)


if __name__ == "__main__":
    main()
