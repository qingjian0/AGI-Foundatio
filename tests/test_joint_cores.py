"""Check the shared training path against independent memory graph construction."""
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from agi_ai.joint_cores import ALL_CORES, DEFAULT_CORES, build_model
from scripts.unified_learning import Collective, tokens


def test_registry_and_all_core_backward():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    model = Collective(ALL_CORES)
    assert len(model.mix) == len(ALL_CORES)
    assert tuple(model.cores) == ALL_CORES[:-2]
    model.examples = [(tokens("0,0>"), tokens("R"))]
    loss = model.joint_loss(tokens("1,0>"), tokens("D"))
    loss.backward()
    for name in ("dense", "sparse"):
        grad = model.cores[name].embedding.weight.grad
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert torch.isfinite(model.mix.grad).all()
    with pytest.raises(ValueError, match="unsupported"):
        build_model("typo")
    with pytest.raises(ValueError, match="distinct"):
        Collective([*DEFAULT_CORES, "a"])


def test_one_bank_per_update_and_episode():
    torch.manual_seed(17)
    model = Collective(["a", "c"])
    inputs = torch.cat([tokens("1,0>"), tokens("0,1>")])
    labels = torch.cat([tokens("D"), tokens("R")])
    model.examples = [(tokens("0,0>"), tokens("D")), (tokens("0,0>"), tokens("R"))]
    old = F.cross_entropy(model(inputs)[:, -1], labels.flatten())
    old = old + 0.1 * model.sequence_loss(inputs, labels)
    old.backward()
    gradients = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    with patch.object(model, "memory_bank", wraps=model.memory_bank) as build:
        new = model.joint_loss(inputs, labels)
        torch.testing.assert_close(new, old)
        new.backward()
        assert build.call_count == 1
        for name, param in model.named_parameters():
            if name in gradients:
                torch.testing.assert_close(param.grad, gradients[name], rtol=1e-4, atol=1e-6)
        model.play_episode("replay", (1, 0))
        assert build.call_count == 2
        model.examples.append((tokens("0,1>"), tokens("R")))
        model.play_episode("direct", (1, 0))
        assert build.call_count == 3
