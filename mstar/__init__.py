"""mstar — disaggregated multimodal inference engine.

The Python SDK is exposed lazily so ``import mstar`` stays cheap and the
server code paths never pull in the client's HTTP dependencies:

    from mstar import MStarClient
"""

from __future__ import annotations

import importlib
import os
from typing import TYPE_CHECKING

# MSTAR_DETERMINISTIC=1 (set by seeded synthesis): bitwise-reproducible serving across server
# starts. Deterministic cuBLAS/torch algorithms (which also makes torch.compile pick kernel
# configs without run-to-run benchmarking), plus the fixed configs in utils/sampling.py and
# engine/cuda_graph_runner.py. Set before torch initializes CUDA in every server process.
if os.environ.get("MSTAR_DETERMINISTIC") == "1":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.use_deterministic_algorithms(True, warn_only=True)

if TYPE_CHECKING:  # for type checkers / IDEs only — no runtime import cost
    from mstar.client import AudioBuffer, GenerateResult, MStarClient  # noqa: F401

_LAZY: dict[str, tuple[str, str]] = {
    "MStarClient": ("mstar.client", "MStarClient"),
    "GenerateResult": ("mstar.client", "GenerateResult"),
    "AudioBuffer": ("mstar.client", "AudioBuffer"),
}

__all__ = list(_LAZY)


def __getattr__(name: str):
    if name in _LAZY:
        module, attr = _LAZY[name]
        return getattr(importlib.import_module(module), attr)
    raise AttributeError(f"module 'mstar' has no attribute {name!r}")
