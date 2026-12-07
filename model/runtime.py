"""Opt-in device and matmul policy shared by training, export, and crosscheck."""

import os
from typing import Literal

import torch

MatmulPrecision = Literal["auto", "highest", "high"]


def resolve_device(requested: str) -> torch.device:
    if requested.isdigit():
        requested = f"cuda:{requested}"
    if requested == "auto":
        if torch.cuda.is_available():
            requested = "cuda:0"
        elif torch.backends.mps.is_available():
            requested = "mps"
        else:
            requested = "cpu"
    device = torch.device(requested)
    if device.type == "cuda":
        device = torch.device("cuda", 0 if device.index is None else device.index)
        torch.cuda.set_device(device)
    return device


def configure_matmul(device_type: str, precision: MatmulPrecision) -> None:
    if (
        device_type == "cuda"
        and os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1"
    ):
        raise RuntimeError(
            "Unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE before running with --matmul-precision"
        )
    if device_type != "cuda" or os.environ.get("NVIDIA_TF32_OVERRIDE") == "0":
        precision = "highest"
    elif precision == "auto":
        precision = "high"
    torch.set_float32_matmul_precision(precision)
    print(f"Runtime matmul precision for {device_type}: {precision}", flush=True)
