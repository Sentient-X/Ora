"""Optional, episode-scoped residual at the frozen vision merger. Simulation only."""

import hashlib
import io
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import numpy as np
import torch


class Steering:
    def __init__(self, path: Path, checkpoint, device):
        raw = path.read_bytes()
        self.digest = hashlib.sha256(raw).hexdigest()
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            if f["version"].item() != 1 or str(f["checkpoint"]) != checkpoint:
                raise ValueError("steering checkpoint mismatch")
            self.identities = tuple(f["identities"].tolist())
            self.grid = f["grid"].tolist()
            if len(set(self.identities)) != 3 or len(self.identities) != 3 or self.grid != [[1, 28, 38]] * 3:
                raise ValueError("unexpected steering layout")
            rank = f["down"].shape[-1]
            if not 0 < rank <= 256:
                raise ValueError("invalid steering rank")

            def load(name, shape):
                a = f[name]
                if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
                    raise ValueError(f"invalid steering {name}")
                return torch.as_tensor(a, device=device)

            self.down = load("down", (4096, rank))
            self.up = load("up", (rank, 4096))
            self.bias = load("bias", (3, 3, 266, rank))
        self.current = ContextVar("sx_body", default=None)

    @contextmanager
    def activate(self, identity, grid):
        if grid.tolist() != self.grid:
            raise ValueError("expected ABC camera grid")
        body = self.identities.index(identity)
        token = self.current.set(body)
        try:
            yield
        finally:
            self.current.reset(token)

    def __call__(self, module, inputs, value):
        body = self.current.get()
        if body is None:
            return value
        if value.shape != (798, 4096):
            raise ValueError("unexpected merged image shape")
        x = value.float().reshape(3, 266, 4096)
        return (x + (x @ self.down + self.bias[body]) @ self.up).to(value.dtype).reshape_as(value)
