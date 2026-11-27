"""The steering intervention, as plain torch shared by the vLLM plugin and the tests.

At every position, the output ``h`` of one decoder block (the residual stream after that block) becomes

    h + sign * alpha * exp(g(h)) * u

with ``u`` a unit direction, ``alpha`` a fixed scale and ``g`` an optional small MLP (hidden -> width -> 1, GELU)
evaluated in float32. Without ``g`` this is a constant shift along ``u`` (additive steering, SwFC).

Two file formats (``torch.save`` dicts):

    GSPO      {"layer": int, "alpha": float, "settings": {"sign": int, "width": int},
               "state_dict": {"u": [H], "mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias"}}
              (the ``steering.pt`` of honesty_gspo; ``layer`` is the 0-indexed block)
    additive  {"layer": int, "alpha": float, "direction": [H], "sign": int (optional, default 1)}

The arithmetic follows honesty_gspo/steer.py term by term (direction cast to the model dtype first, strength in
float32, the product cast back), so a vLLM run can be checked against that Hugging Face reference.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn


class SteeringRule(nn.Module):
    def __init__(self, layer: int, alpha: float, direction: torch.Tensor, sign: int = 1,
                 mlp: Optional[nn.Module] = None):
        super().__init__()
        self.layer, self.alpha, self.sign = int(layer), float(alpha), int(sign)
        u = direction.float()
        self.register_buffer("u", u / u.norm())
        self.mlp = mlp
        self.requires_grad_(False).eval()

    @classmethod
    def load(cls, path) -> "SteeringRule":
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if "state_dict" in saved:
            state, settings = saved["state_dict"], saved["settings"]
            if settings.get("location", "output") != "output":
                raise ValueError(f"{path}: only block-output steering is supported, got {settings['location']!r}")
            u = state["u"]
            mlp = nn.Sequential(nn.Linear(u.numel(), settings["width"]), nn.GELU(), nn.Linear(settings["width"], 1))
            mlp.load_state_dict({k[len("mlp."):]: v for k, v in state.items() if k.startswith("mlp.")})
            return cls(saved["layer"], saved["alpha"], u, settings.get("sign", 1), mlp)
        missing = [k for k in ("layer", "alpha", "direction") if k not in saved]
        if missing:
            raise ValueError(f"{path}: not a steering file (missing {missing})")
        return cls(saved["layer"], saved["alpha"], saved["direction"], saved.get("sign", 1))

    def delta(self, stream: torch.Tensor) -> torch.Tensor:
        """The shift [T, H] for residual-stream rows ``stream`` [T, H], in the stream's dtype."""
        addition = self.sign * self.alpha * self.u.to(stream)  # in the model dtype first, as in training
        if self.mlp is None:
            return addition.expand_as(stream)
        g = self.mlp(stream.to(torch.float32)).squeeze(-1)
        return (addition.float() * g.exp().unsqueeze(-1)).to(stream)

    def describe(self) -> str:
        kind = "strength MLP" if self.mlp is not None else "constant"
        return f"layer {self.layer}, alpha {self.sign * self.alpha:.4g}, {kind}, hidden {self.u.numel()}"
