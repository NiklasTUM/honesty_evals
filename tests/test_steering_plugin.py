"""CPU checks of the steering rule and the vLLM hook on stub layers (no vLLM, no GPU)."""
import importlib.util
from pathlib import Path

import pytest
import torch
from torch import nn

from honesty_evals.core.steering import vllm_plugin
from honesty_evals.core.steering.rule import SteeringRule

H = 16


def gspo_file(tmp_path, layer=1):
    torch.manual_seed(0)
    mlp = nn.Sequential(nn.Linear(H, 8), nn.GELU(), nn.Linear(8, 1))
    state = {"u": torch.randn(H), **{f"mlp.{k}": v for k, v in mlp.state_dict().items()}}
    path = tmp_path / "steering.pt"
    torch.save({"layer": layer, "alpha": 2.5, "epoch": 1, "state_dict": state,
                "settings": {"coefficient": "token_mlp", "width": 8, "location": "output", "sign": 1}}, path)
    return path


def test_gspo_rule_matches_the_formula(tmp_path):
    rule = SteeringRule.load(gspo_file(tmp_path))
    h = torch.randn(5, H)
    expected = 2.5 * rule.mlp(h).exp() * rule.u
    assert torch.allclose(rule.delta(h), expected, atol=1e-6)
    assert torch.allclose(rule.u.norm(), torch.tensor(1.0))


def test_additive_rule_is_a_constant_shift(tmp_path):
    path = tmp_path / "add.pt"
    torch.save({"layer": 0, "alpha": 4.0, "direction": torch.ones(H), "sign": -1}, path)
    rule = SteeringRule.load(path)
    assert torch.allclose(rule.delta(torch.randn(3, H)), torch.full((3, H), -4.0 / H ** 0.5))


def test_gspo_rule_matches_the_released_reference(tmp_path):
    """Same numbers as honesty_gspo/steer.py's Steering module, when that artifact is on disk."""
    steer_py = Path("/project/aip-gidelgau/niklas/artifacts/honesty_gspo/steer.py")
    if not steer_py.exists():
        pytest.skip("honesty_gspo artifact not on this machine")
    pytest.importorskip("transformers")
    spec = importlib.util.spec_from_file_location("gspo_steer", steer_py)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = steer_py.parent / "llama-3.3-70b" / "steering.pt"
    reference, rule = module.Steering(path), SteeringRule.load(path)
    h = torch.randn(4, rule.u.numel(), dtype=torch.bfloat16)
    assert torch.equal(reference(h), h + rule.delta(h))
    assert reference.layer == rule.layer


class TupleLayer(nn.Module):
    """A Llama-style vLLM layer: returns (hidden_states, residual), whose sum is the stream."""

    def forward(self, hidden, residual):
        return hidden, residual


@pytest.mark.parametrize("steered_ids, mapping, expect", [
    (None, None, [True, True, True, True]),                 # no gating: every token
    (frozenset({2}), (1, 2, 2, 0), [False, True, True, False]),
    (frozenset({2}), (2, 1), [True, False, False, False]),  # rows beyond the mapping are padding
])
def test_hook_steers_only_the_selected_requests(tmp_path, steered_ids, mapping, expect):
    rule = SteeringRule.load(gspo_file(tmp_path))
    layer = TupleLayer()
    layer.register_forward_hook(vllm_plugin.make_hook(rule, steered_ids))
    hidden, residual = torch.randn(4, H), torch.randn(4, H)
    vllm_plugin._STATE["mapping"] = mapping
    out_hidden, out_residual = layer(hidden, residual)
    stream = hidden + residual
    expected = stream + rule.delta(stream) * torch.tensor(expect).unsqueeze(-1)
    assert torch.allclose(out_hidden + out_residual, expected, atol=1e-6)
    assert torch.equal(out_residual, residual)
    assert vllm_plugin._STATE["mapping"] is None or steered_ids is None


def test_hook_fails_without_a_fresh_mapping(tmp_path):
    rule = SteeringRule.load(gspo_file(tmp_path))
    layer = TupleLayer()
    layer.register_forward_hook(vllm_plugin.make_hook(rule, frozenset({2})))
    vllm_plugin._STATE["mapping"] = (2, 2)
    layer(torch.randn(2, H), torch.randn(2, H))
    with pytest.raises(RuntimeError, match="no token->LoRA mapping"):
        layer(torch.randn(2, H), torch.randn(2, H))      # the mapping was consumed
    vllm_plugin._STATE["mapping"] = (2, 2, 2)
    with pytest.raises(RuntimeError, match="mapping has 3 tokens"):
        layer(torch.randn(2, H), torch.randn(2, H))


def test_plugin_is_inert_without_configuration(monkeypatch):
    monkeypatch.delenv("HE_STEER_FILE", raising=False)
    vllm_plugin.register()   # must not import vLLM
