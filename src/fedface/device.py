import os
import torch


def get_device() -> torch.device:
    """Select GPU when available; otherwise use CPU."""
    mode = os.getenv("FEDFACE_DEVICE", "auto").lower()

    if mode == "cpu":
        return torch.device("cpu")

    if mode == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is unavailable."
            )
        return torch.device("cuda")

    if mode != "auto":
        raise ValueError(
            "FEDFACE_DEVICE must be auto, cpu, or cuda."
        )

    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )