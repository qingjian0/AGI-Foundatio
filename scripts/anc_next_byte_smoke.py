"""Next-byte ANC training smoke test on synthetic text, with checkpoint replay."""
import copy
import io
import json

import torch
from torch.nn import functional as F

from scripts.anc_tree_lm import ANCTaskAdapter


def run(seed, device):
    torch.manual_seed(seed)
    model = ANCTaskAdapter().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    raw = ("the red bird visits the nest at noon.\n" * 32).encode()
    ids = torch.tensor(list(raw[:257]), dtype=torch.long, device=device).reshape(1, -1)

    def objective(net):
        logits, _ = net(ids[:, :-1])
        return F.cross_entropy(logits.reshape(-1, 256), ids[:, 1:].reshape(-1))

    def step(net, optimizer):
        optimizer.zero_grad()
        loss = objective(net)
        loss.backward()
        optimizer.step()
        return float(loss.detach())

    initial = float(objective(model).detach())
    for _ in range(12):
        step(model, opt)
    saved = io.BytesIO()
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict()}, saved)
    expected = step(model, opt)
    saved.seek(0)
    checkpoint = torch.load(saved, map_location=device, weights_only=True)
    replay = copy.deepcopy(model)
    replay.load_state_dict(checkpoint["model"])
    replay_opt = torch.optim.AdamW(replay.parameters(), lr=0.003)
    replay_opt.load_state_dict(checkpoint["optimizer"])
    actual = step(replay, replay_opt)
    for a, b in zip(model.parameters(), replay.parameters()):
        torch.testing.assert_close(a, b)
    with torch.no_grad():
        full, _ = model(ids[:, :-1])
        left, state = model(ids[:, :128])
        right, _ = model(ids[:, 128:-1], state=state)
        torch.testing.assert_close(torch.cat((left, right), dim=1), full)
    return {"seed": seed, "device": device, "initial_loss": initial,
            "replay_loss": actual, "expected_loss": expected, "checkpoint_replay": True}


if __name__ == "__main__":
    import os

    torch.set_num_threads(1)
    device = "cuda" if os.environ.get("ANC_CUDA_CONTRACT") == "1" else "cpu"
    for seed in (17, 29, 43):
        print(json.dumps(run(seed, device)), flush=True)
