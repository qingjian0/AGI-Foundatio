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



def run_sampler_replay(seed, device):
    """Resume random next-byte minibatches, including sampler and RNG state."""
    torch.manual_seed(seed)
    model = ANCTaskAdapter().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    sampler = torch.Generator().manual_seed(seed + 1000)
    train = torch.tensor(list("".join(
        f"the red bird visits nest {i:04d} at noon.\n" for i in range(128)
    ).encode()), dtype=torch.long)
    validation = torch.tensor(list("".join(
        f"the blue bird visits nest {i:04d} at dusk.\n" for i in range(9000, 9016)
    ).encode()), dtype=torch.long, device=device)
    width = 32

    def step(net, opt, rng):
        starts = torch.randint(len(train) - width, (4,), generator=rng)
        index = starts[:, None] + torch.arange(width + 1)
        ids = train[index].to(device)
        opt.zero_grad(set_to_none=True)
        logits, _ = net(ids[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, 256), ids[:, 1:].reshape(-1))
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in net.parameters())
        opt.step()
        return starts, loss.detach()

    @torch.no_grad()
    def heldout(net):
        logits, _ = net(validation[:-1].reshape(1, -1))
        loss = F.cross_entropy(logits.reshape(-1, 256), validation[1:])
        assert torch.isfinite(loss)
        return float(loss / torch.log(loss.new_tensor(2.0)))

    before = heldout(model)
    for _ in range(4):
        step(model, optimizer, sampler)
    saved = io.BytesIO()
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "sampler": sampler.get_state(), "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device == "cuda" else None,
                "completed_steps": 4, "processed_bytes": 4 * 4 * width}, saved)
    expected = [step(model, optimizer, sampler) for _ in range(3)]
    expected_sampler = sampler.get_state()
    expected_cpu_rng = torch.get_rng_state()
    expected_cuda_rng = torch.cuda.get_rng_state(device) if device == "cuda" else None

    saved.seek(0)
    checkpoint = torch.load(saved, map_location="cpu", weights_only=True)
    assert checkpoint["completed_steps"] == 4
    assert checkpoint["processed_bytes"] == 4 * 4 * width
    replay = ANCTaskAdapter().to(device)
    replay.load_state_dict(checkpoint["model"])
    replay_opt = torch.optim.AdamW(replay.parameters(), lr=0.003)
    replay_opt.load_state_dict(checkpoint["optimizer"])
    replay_sampler = torch.Generator()
    replay_sampler.set_state(checkpoint["sampler"])
    torch.set_rng_state(checkpoint["cpu_rng"])
    if device == "cuda":
        torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
    for starts, loss in expected:
        actual_starts, actual_loss = step(replay, replay_opt, replay_sampler)
        assert torch.equal(actual_starts, starts)
        torch.testing.assert_close(actual_loss, loss, atol=0, rtol=0)
    assert torch.equal(replay_sampler.get_state(), expected_sampler)
    assert torch.equal(torch.get_rng_state(), expected_cpu_rng)
    if device == "cuda":
        assert torch.equal(torch.cuda.get_rng_state(device), expected_cuda_rng)
    for left, right in zip(model.parameters(), replay.parameters()):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
        a, b = optimizer.state[left], replay_opt.state[right]
        assert a.keys() == b.keys()
        for name in a:
            torch.testing.assert_close(a[name], b[name], atol=0, rtol=0)

    # Separate held-out synthetic text; no claim of formal corpus training.
    after = heldout(replay)
    return {"seed": seed, "device": device, "sampler_replay_steps": 3,
            "processed_bytes": 7 * 4 * width, "optimizer_replay_exact": True,
            "sampler_replay_exact": True, "initial_heldout_bpb": before,
            "final_heldout_bpb": after}

if __name__ == "__main__":
    import os

    torch.set_num_threads(1)
    device = "cuda" if os.environ.get("ANC_CUDA_CONTRACT") == "1" else "cpu"
    for seed in (17, 29, 43):
        print(json.dumps(run(seed, device)), flush=True)
        print(json.dumps(run_sampler_replay(seed, device)), flush=True)
