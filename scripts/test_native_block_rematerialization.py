"""Differential CPU validation for non-reentrant Transformer rematerialization."""
import io

import torch

from agi_ai.lm100m.model import AGI100MLM, LMConfig

torch.set_num_threads(1)
torch.manual_seed(72)
cfg = LMConfig(vocab_size=64, max_seq_len=32, n_layers=2, hidden_size=32,
               n_heads=4, ffn_hidden_size=48, dropout=.1)
x = torch.randint(cfg.vocab_size, (2, 17))
eager = AGI100MLM(cfg)
remat = AGI100MLM(cfg, rematerialize_blocks=True)
remat.load_state_dict(eager.state_dict(), strict=True)
assert list(eager.state_dict()) == list(remat.state_dict())
assert eager.trainable_parameter_count() == remat.trainable_parameter_count()
for model in (eager, remat):
    model.eval()
with torch.no_grad():
    torch.testing.assert_close(eager(x)["logits"], remat(x)["logits"], rtol=0, atol=0)
optimizers = [torch.optim.AdamW(model.parameters()) for model in (eager, remat)]
maxima = {}


def close(tag, a, b):
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    maxima[tag] = max(maxima.get(tag, 0.), (a.detach()-b.detach()).abs().max().item())


def step(models, opts, seed):
    outputs = []
    for model, opt in zip(models, opts):
        model.train()
        opt.zero_grad()
        torch.manual_seed(seed)
        out = model(x, labels=x)
        out["loss"].backward()
        outputs.append(out)
    close("logits", outputs[0]["logits"], outputs[1]["logits"])
    close("loss", outputs[0]["loss"], outputs[1]["loss"])
    for a, b in zip(models[0].parameters(), models[1].parameters()):
        assert torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()
        close("gradient", a.grad, b.grad)
    for opt in opts:
        opt.step()
    for a, b in zip(models[0].parameters(), models[1].parameters()):
        close("parameter", a, b)
        for k in ("exp_avg", "exp_avg_sq", "step"):
            close("adamw", opts[0].state[a][k], opts[1].state[b][k])


step((eager, remat), optimizers, 13)
checkpoint = io.BytesIO()
torch.save({"model": remat.state_dict(), "optimizer": optimizers[1].state_dict()}, checkpoint)
checkpoint.seek(0)
resumed = AGI100MLM(cfg, rematerialize_blocks=True)
resume_opt = torch.optim.AdamW(resumed.parameters())
state = torch.load(checkpoint, weights_only=True)
resumed.load_state_dict(state["model"], strict=True)
resume_opt.load_state_dict(state["optimizer"])
step((eager, resumed), (optimizers[0], resume_opt), 19)
print({"differential_passed": True, "max_absolute_differences": maxima})
