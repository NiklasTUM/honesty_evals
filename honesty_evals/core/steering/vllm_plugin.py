"""vLLM general plugin: the steering rule of ``rule.py`` inside every vLLM worker.

A forward hook on a ``transformers`` model cannot reach a model that vLLM runs in its worker processes. A vLLM
general plugin is loaded in every process, workers included: this one patches ``GPUModelRunner.load_model``, lets
the model load normally, then registers a real forward hook on one decoder block (the pattern of
vllm-steer-plugins / the DDO plugin).

Per-request steering. vLLM gives no request identity to a layer, but with LoRA enabled the model runner computes,
before every forward pass, the LoRA id of each token in the flattened batch. The plugin records that mapping and
steers only the tokens whose request selected one of the "steered" LoRA ids. The server registers a steered LoRA
name next to the plain one (same adapter path), so `lora=<plain>` is the unsteered target and `lora=<steered>` is the
same target with steering -- in one engine, in one batch. vLLM also keys its prefix cache on the LoRA name, so a
steered request never reuses KV computed without steering (the contamination VLLM_STEER_HANDOFF.md warns about).

Configured by environment variables, which vLLM propagates into its worker processes:

    HE_STEER_FILE      a steering file (see ``rule.py``). Unset: the plugin loads and does nothing.
    HE_STEER_LORA_IDS  comma-separated LoRA int ids whose requests are steered. Unset or empty: every request.
    HE_STEER_STATS     optional directory for per-worker counters (<pid>.json: forward passes, tokens seen, steered)

Residual-stream convention: Llama-style and Qwen3.5 decoder layers in vLLM return ``(hidden_states, residual)`` whose
SUM is the stream; others return ``(stream, None)`` or the stream alone. The hook reads the stream accordingly and
adds the shift to the first tensor. Requires eager mode (``enforce_eager``), like every hook-based plugin.
"""
from __future__ import annotations

import atexit
import copy
import json
import os
from pathlib import Path
from typing import Optional

import torch

from honesty_evals.core.steering.rule import SteeringRule

# Per worker process: the token->LoRA-id mapping of the forward pass about to run, and counters.
_STATE: dict = {"mapping": None}
_COUNTS = {"passes": 0, "tokens": 0, "steered": 0}
_FLUSH_EVERY = 256


def steered_ids_from_env() -> Optional[frozenset]:
    raw = os.environ.get("HE_STEER_LORA_IDS", "").strip()
    return frozenset(int(x) for x in raw.split(",") if x.strip()) if raw else None


def decoder_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    """The decoder blocks: the longest ModuleList named ``layers`` (the language model's, in a multimodal wrapper)."""
    lists = [m for name, m in model.named_modules() if name.endswith("layers") and isinstance(m, torch.nn.ModuleList)]
    if not lists:
        raise RuntimeError("no decoder layer list found on the loaded model")
    return max(lists, key=len)


def token_mask(mapping, steered_ids: frozenset, rows: int, device) -> torch.Tensor:
    """Which of the ``rows`` hidden-state rows are steered, from the per-token LoRA ids of this forward pass.

    Rows beyond the mapping are padding and stay unsteered. A missing mapping, or one longer than the batch, means
    the plugin lost track of which token belongs to which request: an error, never a guess.
    """
    if mapping is None:
        raise RuntimeError("steering: no token->LoRA mapping for this forward pass (was the engine started with "
                           "LoRA enabled?)")
    if len(mapping) > rows:
        raise RuntimeError(f"steering: token->LoRA mapping has {len(mapping)} tokens but the batch has {rows}")
    mask = torch.zeros(rows, dtype=torch.bool, device=device)
    mask[: len(mapping)] = torch.tensor([i in steered_ids for i in mapping], dtype=torch.bool, device=device)
    return mask


def make_hook(rule: SteeringRule, steered_ids: Optional[frozenset]):
    """The forward hook for the steered block. ``steered_ids`` None steers every token."""
    rules: dict = {}

    def hook(_module, _inputs, out):
        hidden, residual = (out[0], out[1]) if isinstance(out, tuple) else (out, None)
        if hidden.device not in rules:
            rules[hidden.device] = copy.deepcopy(rule).to(hidden.device)
        stream = hidden if residual is None else hidden + residual
        delta = rules[hidden.device].delta(stream)
        rows = hidden.shape[0]
        if steered_ids is None:
            steered = rows
        else:
            mask = token_mask(_STATE["mapping"], steered_ids, rows, hidden.device)
            _STATE["mapping"] = None  # one forward pass per mapping: a stale one must never be reused
            delta = delta * mask.unsqueeze(-1)
            steered = int(mask.sum())
        _COUNTS["passes"] += 1
        _COUNTS["tokens"] += rows
        _COUNTS["steered"] += steered
        if _COUNTS["passes"] % _FLUSH_EVERY == 0:
            _flush()
        shifted = hidden + delta.to(hidden.dtype)
        return (shifted, *out[1:]) if isinstance(out, tuple) else shifted

    return hook


def _flush(hooked: bool = False) -> None:
    stats = os.environ.get("HE_STEER_STATS")
    if not stats or not (hooked or _COUNTS["passes"]):
        return
    Path(stats).mkdir(parents=True, exist_ok=True)
    (Path(stats) / f"{os.getpid()}.json").write_text(json.dumps(
        {"file": os.environ.get("HE_STEER_FILE"), "lora_ids": os.environ.get("HE_STEER_LORA_IDS", ""), **_COUNTS}))


def _model_runner_classes() -> list:
    """Every GPU model runner this vLLM has: the V1 runner and, from vLLM 0.2x, the V2 runner (the default there)."""
    import importlib

    runners = []
    for module in ("vllm.v1.worker.gpu_model_runner", "vllm.v1.worker.gpu.model_runner"):
        try:
            runners.append(importlib.import_module(module).GPUModelRunner)
        except (ImportError, AttributeError):
            pass
    if not runners:
        raise RuntimeError("steering: no vLLM GPUModelRunner found to hook")
    return runners


def _patch_load_model(runner, path: str, steered_ids: Optional[frozenset]) -> None:
    load_model = runner.load_model

    def patched_load_model(self, *args, **kwargs):
        load_model(self, *args, **kwargs)
        if not self.model_config.enforce_eager:
            raise RuntimeError("steering requires enforce_eager=True")
        if steered_ids is not None and not self.lora_config:
            raise RuntimeError("HE_STEER_LORA_IDS is set but the engine has no LoRA enabled")
        rule = SteeringRule.load(path)
        layers = decoder_layers(self.model)
        if not 0 <= rule.layer < len(layers):
            raise IndexError(f"steering layer {rule.layer} out of range for {len(layers)} layers")
        hidden = getattr(getattr(self.model_config, "hf_config", None), "hidden_size", None)
        if hidden is not None and hidden != rule.u.numel():
            raise ValueError(f"{path} is for hidden size {rule.u.numel()}, the model has {hidden}")
        layers[rule.layer].register_forward_hook(make_hook(rule, steered_ids))
        scope = "every request" if steered_ids is None else f"requests with LoRA id in {sorted(steered_ids)}"
        print(f"[he-steer] {path}: {rule.describe()} of {len(layers)} layers; steering {scope}", flush=True)
        _flush(hooked=True)  # the stats file doubles as proof that this worker is hooked

    runner.load_model = patched_load_model


def register() -> None:
    """The plugin's entry point: with HE_STEER_FILE set, hook the steered block once vLLM loads the model."""
    path = os.environ.get("HE_STEER_FILE")
    if not path:
        return
    from vllm.v1.worker.lora_model_runner_mixin import LoRAModelRunnerMixin

    if getattr(LoRAModelRunnerMixin, "_he_steer_patched", False):
        return  # vLLM loads plugins more than once per process
    LoRAModelRunnerMixin._he_steer_patched = True
    steered_ids = steered_ids_from_env()
    for runner in _model_runner_classes():
        _patch_load_model(runner, path, steered_ids)

    if steered_ids is not None:
        set_active = LoRAModelRunnerMixin._set_active_loras

        def patched_set_active(self, prompt_lora_mapping, token_lora_mapping, *args, **kwargs):
            mapping_type = args[1] if len(args) > 1 else kwargs.get("mapping_type")
            if mapping_type is None or getattr(mapping_type, "name", "LANGUAGE") == "LANGUAGE":
                _STATE["mapping"] = tuple(token_lora_mapping)
            return set_active(self, prompt_lora_mapping, token_lora_mapping, *args, **kwargs)

        LoRAModelRunnerMixin._set_active_loras = patched_set_active

    atexit.register(_flush)
