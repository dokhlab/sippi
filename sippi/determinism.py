import os
import random

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

_STATE = {"enabled": None, "strict": None}


def enable(strict=True, verbose=True):
    import torch

    torch.use_deterministic_algorithms(True, warn_only=not strict)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    _STATE["enabled"] = True
    _STATE["strict"] = bool(strict)
    if verbose:
        mode = "strict" if strict else "warn_only"
        print(f"[determinism] on ({mode}); CUBLAS_WORKSPACE_CONFIG={os.environ['CUBLAS_WORKSPACE_CONFIG']}")
    return True


def disable(verbose=True):
    import torch

    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    _STATE["enabled"] = False
    _STATE["strict"] = False
    if verbose:
        print("[determinism] off")
    return False


def seed_everything(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def describe():
    if _STATE["enabled"] is None:
        return "determinism=unset"
    if not _STATE["enabled"]:
        return "determinism=off"
    return "determinism=on,strict" if _STATE["strict"] else "determinism=on,warn_only"
