"""Matched CPU FP64 next-byte training regression on synthetic English."""
import copy
import math

import torch
from torch import nn

try:
    from anc_tree_vjp import Tree, reference
except ModuleNotFoundError:
    from scripts.anc_tree_vjp import Tree, reference


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(256, 32)
        self.w = nn.Parameter(torch.randn(8, 4, 4) * .08)
        self.head = nn.Linear(32, 256)

    def forward_features(self, tokens, tree, state=None):
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape [time, batch]")
        if tokens.dtype != torch.long:
            raise TypeError("tokens must use torch.long byte IDs")
        t, b = tokens.shape
        x = self.embed(tokens).reshape(t, b, 8, 4)
        w = self.w.expand(t, b, -1, -1, -1)
        if state is None:
            state = x.new_zeros(b, 8, 4)
        elif state.shape != (b, 8, 4) or state.device != x.device or state.dtype != x.dtype:
            raise ValueError(
                f"state must have shape {(b, 8, 4)} and match token device and model dtype")
        if t == 0:
            return x, 0, state
        y, ok = Tree.apply(x, w, state, 9) if tree else (reference(x, w, state), 0)
        return y, int(ok), y[-1]

    def forward(self, tokens, tree, state=None):
        y, accepted, next_state = self.forward_features(tokens, tree, state)
        return self.head(y.flatten(2)), accepted, next_state, y


class IntegralCIMLM(LM):
    """ANC fast recurrence with a learned slow integral readout state."""

    def __init__(self):
        super().__init__()
        self.decay_logit = nn.Parameter(torch.full((32,), 2.0))
        self.read_mix_logit = nn.Parameter(torch.full((32,), 2.1972246))

    def forward(self, tokens, tree, state=None):
        fast_state = None if state is None else state[0]
        slow_state = None if state is None else state[1]
        hidden, accepted, next_fast = self.forward_features(tokens, tree, fast_state)
        hidden = hidden.flatten(2)
        batch_size = tokens.shape[1]
        if slow_state is None:
            slow_state = hidden.new_zeros(batch_size, 32)
        elif (slow_state.shape != (batch_size, 32)
              or slow_state.device != hidden.device or slow_state.dtype != hidden.dtype):
            raise ValueError("slow state must match the batch, device, and model dtype")
        if tokens.shape[0] == 0:
            return self.head(hidden), accepted, (next_fast, slow_state), hidden

        decay = self.decay_logit.sigmoid()
        read_mix = self.read_mix_logit.sigmoid()
        reads = []
        for hidden_t in hidden.unbind(0):
            slow_state = decay * slow_state + (1 - decay) * hidden_t
            reads.append(read_mix * hidden_t + (1 - read_mix) * slow_state)
        return (self.head(torch.stack(reads)), accepted,
                (next_fast, slow_state), hidden)


class AffineControlLM(LM):
    """Parameter-matched readout control without an integral state."""

    def __init__(self):
        super().__init__()
        self.read_scale = nn.Parameter(torch.ones(32))
        self.read_bias = nn.Parameter(torch.zeros(32))

    def forward(self, tokens, tree, state=None):
        hidden, accepted, next_state = self.forward_features(tokens, tree, state)
        hidden = hidden.flatten(2)
        logits = self.head(hidden * self.read_scale + self.read_bias)
        return logits, accepted, next_state, hidden


class StableMemoryLM(LM):
    """Unified ANC fast recurrence and stable associative readout."""

    def __init__(self):
        super().__init__()
        from agi_ai.anc_stable_memory import StableMemory

        self.memory = StableMemory(32, 8, 8)
        self.memory_mix = nn.Parameter(torch.full((32,), -2.0))

    def forward(self, tokens, tree, state=None):
        fast, memory = (None, None) if state is None else state
        hidden, accepted, next_fast = self.forward_features(tokens, tree, fast)
        hidden = hidden.flatten(2)
        read, next_memory = self.memory(hidden.transpose(0, 1), memory)
        logits = self.head(hidden + self.memory_mix.sigmoid() * read.transpose(0, 1))
        return logits, accepted, (next_fast, next_memory), hidden


class ANCTaskAdapter(nn.Module):
    """Adapt ANC time-major recurrence to the shared batch-major task API."""

    def __init__(self, integral_memory=False, affine_control=False, stable_memory=False):
        super().__init__()
        if sum(map(bool, (integral_memory, affine_control, stable_memory))) > 1:
            raise ValueError("memory candidates and controls are exclusive")
        if stable_memory:
            model = StableMemoryLM()
        elif integral_memory:
            model = IntegralCIMLM()
        elif affine_control:
            model = AffineControlLM()
        else:
            model = LM()
        self.model = model.double()

    def forward(self, input_ids, state=None):
        logits, _, next_state, _ = self.model(input_ids.transpose(0, 1), True, state)
        return logits.transpose(0, 1), next_state


def batch(start, device="cpu"):
    # Disjoint numeric IDs, shared template. No formal corpus.
    return torch.tensor([list(f"the red bird visits nest {i:04d} at noon.\n".encode())
                         for i in range(start, start+8)], device=device).T.contiguous()


def loss(model, data, tree):
    logits, ok, _, _ = model(data[:-1], tree)
    return nn.functional.cross_entropy(logits.flatten(0, 1), data[1:].flatten()), ok


def train_from_init(initial, seed, device):
    """Compare full, width-7 and norm-routed updates from identical untrained FP64 weights."""
    from statistics import median
    from time import perf_counter

    nets = [copy.deepcopy(initial) for _ in range(3)]
    opts = [torch.optim.AdamW(net.parameters(), lr=.01) for net in nets]
    samples = [[], [], []]
    widths = {}
    direct = [0, 0, 0]
    calls = [0, 0, 0]
    peaks = {"loss": 0., "weight": 0., "grad": 0., "moment": 0.}

    def check(name, left, right):
        torch.testing.assert_close(left, right, atol=1e-9 if name == "loss" else 1e-8, rtol=0)
        delta = (left.detach() - right.detach()).abs().max().item()
        peaks[name] = max(peaks[name], delta)

    def predict(i, data):
        state, outputs, hits = None, [], 0
        width = 7 if i else len(data)-1
        if i == 2:
            # Routing heuristic only. Every chunk still requires Tree certification.
            bound = nets[i].w.detach().abs().sum(-1).amax().item()
            width = len(data)-1 if bound <= 1.05 else (13 if bound <= 1.6 else 9)
            if torch.is_grad_enabled():
                widths[width] = widths.get(width, 0) + 1
        for part in data[:-1].split(width):
            out, flag, state, _ = nets[i](part, True, state)
            outputs.append(out)
            hits += flag
        logits = torch.cat(outputs) if len(outputs) > 1 else outputs[0]
        objective = nn.functional.cross_entropy(logits.flatten(0, 1), data[1:].flatten())
        return objective, hits, len(outputs)

    def clock():
        if device == "cuda":
            torch.cuda.synchronize()
        return perf_counter()

    for step in range(96):
        data = batch(8*step, device=device)
        losses = [None] * 3
        for offset in range(3):
            i = (step + offset) % 3
            start = clock()
            opts[i].zero_grad(set_to_none=True)
            objective, hits, count = predict(i, data)
            objective.backward()
            opts[i].step()
            elapsed = clock() - start
            if step >= 8:
                samples[i].append(elapsed * 1000)
            losses[i] = objective.detach()
            calls[i] += count
            direct[i] += hits
        for i in (1, 2):
            check("loss", losses[0], losses[i])
            for a, b in zip(nets[0].parameters(), nets[i].parameters()):
                check("grad", a.grad, b.grad)
                check("weight", a, b)
                for key in ("exp_avg", "exp_avg_sq"):
                    check("moment", opts[0].state[a][key], opts[i].state[b][key])
    with torch.no_grad():
        val = batch(9000, device=device)
        ref, _ = loss(nets[0], val, False)
        score, hits, count = predict(1, val)
        check("loss", score, ref)
        adaptive, ok, total = predict(2, val)
        check("loss", adaptive, ref)
    assert direct[1] == calls[1] > 0 and hits == count
    print({"from_init_seed": seed, "device": device, "steps": 96,
           "train_direct": direct, "train_calls": calls, "val_chunks": hits,
           "bpb": score.item()/math.log(2), "errors": peaks,
           "timed_steps": len(samples[0]), "full_ms": median(samples[0]),
           "width7_ms": median(samples[1]), "adaptive_ms": median(samples[2]),
           "adaptive_bpb": adaptive.item()/math.log(2), "widths": widths,
           "adaptive_val": [ok, total]}, flush=True)
    assert sum(widths.values()) == 96 and direct[2] == calls[2] and ok == total


def run(seed, device="cpu"):
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    a = LM().to(device).double()
    train_from_init(a, seed, device)
    b = copy.deepcopy(a)
    opts = [torch.optim.AdamW(m.parameters(), lr=.01) for m in (a,b)]
    val = batch(9000, device=device)
    empty_state = torch.randn(8, 8, 4, dtype=torch.float64, device=device)
    empty_logits, empty_ok, carried_state, empty_hidden = b(
        torch.empty(0, 8, dtype=torch.long, device=device), True, empty_state)
    assert empty_logits.shape == (0, 8, 256)
    assert empty_hidden.shape == (0, 8, 8, 4)
    assert empty_ok == 0 and carried_state is empty_state
    try:
        b(torch.empty(0, 8, dtype=torch.long, device=device), True,
          torch.zeros(7, 8, 4, dtype=torch.float64, device=device))
    except ValueError:
        pass
    else:
        raise AssertionError("state batch mismatch was accepted")
    before = loss(a, val, False)[0].item()/math.log(2)
    direct = 0
    peak = {"loss": 0., "grad": 0., "weight": 0.}

    def check(key, u, v):
        torch.testing.assert_close(u, v, atol=1e-8, rtol=0)
        peak[key] = max(peak[key], (u-v).detach().abs().max().item())

    def paired_step(step):
        nonlocal direct
        data = batch(8*step, device=device)
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        left, _ = loss(a, data, False)
        right, ok = loss(b, data, True)
        if not ok and direct == step:
            print({'seed': seed, 'first_fallback_step': step + 1}, flush=True)
        direct += ok
        check('loss', left, right)
        left.backward()
        right.backward()
        for p,q in zip(a.parameters(), b.parameters()):
            check('grad', p.grad, q.grad)
        for opt in opts:
            opt.step()
        for p,q in zip(a.parameters(), b.parameters()):
            check('weight', p, q)
    for step in range(32):
        paired_step(step)
    with torch.no_grad():
        ref, _ = loss(a, val, False)
        result, accepted = loss(b, val, True)
        check('loss', ref, result)
        after = result.item()/math.log(2)
        altered = val.clone()
        altered[16:] = (altered[16:]+1)%256
        check_prefix = b(val, True)[0][:16]
        torch.testing.assert_close(check_prefix, b(altered, True)[0][:16], atol=1e-9, rtol=0)
        tokens = val[:-1]
        full_logits, _, _, _ = b(tokens, True)
        chunk_logits = []
        state = None
        for chunk in tokens.split(7):
            logits, _, state, _ = b(chunk, True, state)
            chunk_logits.append(logits)
        torch.testing.assert_close(torch.cat(chunk_logits), full_logits,
                                   atol=1e-9, rtol=0)
    full_logits, _, _, _ = b(tokens, True)
    probe = torch.randn_like(full_logits)
    full_grads = torch.autograd.grad((full_logits * probe).sum(), tuple(b.parameters()))
    stream_grad_error = 0.
    for width in (1, 7, 13, 64):
        chunk_logits = []
        state = None
        for chunk in tokens.split(width):
            logits, _, state, _ = b(chunk, True, state)
            chunk_logits.append(logits)
        chunked_logits = torch.cat(chunk_logits)
        torch.testing.assert_close(chunked_logits, full_logits, atol=1e-9, rtol=0)
        chunked_grads = torch.autograd.grad(
            (chunked_logits * probe).sum(), tuple(b.parameters()))
        for full, chunked in zip(full_grads, chunked_grads):
            torch.testing.assert_close(full, chunked, atol=1e-8, rtol=0)
            stream_grad_error = max(
                stream_grad_error, (full - chunked).abs().max().item())
    assert direct == 32 and accepted and after < before
    # Fork the trained model and AdamW moments together, keeping parameter identity.
    control, control_opt = copy.deepcopy((b, opts[1]))
    assert all(u is v for u, v in zip(control.parameters(),
                                      control_opt.param_groups[0]["params"]))
    assert control_opt.param_groups[0]["lr"] == 0.01
    control_fallbacks = []
    audit = {"chunks": 0, "direct": 0, "batches": 0, "logits": 0., "grad": 0., "loss": 0.}

    candidate, candidate_opt = copy.deepcopy((control, control_opt))
    trajectory = {"chunks": 0, "direct": 0, "logits": 0., "updates": 0,
                  "weight": 0., "moment": 0., "gradient": 0.}

    def compare_track(key, left, right):
        torch.testing.assert_close(left, right, atol=1e-8, rtol=0)
        error = (left.detach() - right.detach()).abs().max().item()
        trajectory[key] = max(trajectory[key], error)

    def streamed_control(data, control=control, audit=audit):
        state = None
        outputs = []
        for part in data[:-1].split(7):
            out, flag, state, _ = control(part, True, state)
            outputs.append(out)
            audit["chunks"] += 1
            audit["direct"] += flag
        logits = torch.cat(outputs)
        with torch.no_grad():
            serial_logits, _, terminal, _ = control(data[:-1], False)
            torch.testing.assert_close(logits, serial_logits, atol=1e-9, rtol=0)
            torch.testing.assert_close(state, terminal, atol=1e-9, rtol=0)
            audit["logits"] = max(audit["logits"], (logits-serial_logits).abs().max().item())
        return nn.functional.cross_entropy(logits.flatten(0, 1), data[1:].flatten())

    # Keep the original step-32 regression, then continue the same optimizers.
    # Matched lower LR for the extension only. Preserve the original 32 updates.
    for opt in opts:
        for group in opt.param_groups:
            group['lr'] = 0.001
    for step in range(32, 96):
        paired_step(step)
        control_opt.zero_grad(set_to_none=True)
        sample = batch(8*step, device=device)
        objective, ok = loss(control, sample, True)
        streamed_loss = streamed_control(sample)
        torch.testing.assert_close(streamed_loss, objective, atol=1e-9, rtol=0)
        audit["loss"] = max(audit["loss"], abs(streamed_loss.item() - objective.item()))
        probe_grads = torch.autograd.grad(streamed_loss, tuple(control.parameters()))
        if not ok:
            control_fallbacks.append(step + 1)
        assert torch.isfinite(objective)
        objective.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in control.parameters())
        for param, grad in zip(control.parameters(), probe_grads):
            torch.testing.assert_close(param.grad, grad, atol=1e-8, rtol=0)
            audit["grad"] = max(audit["grad"], (param.grad-grad).abs().max().item())
        audit["batches"] += 1
        candidate_opt.zero_grad(set_to_none=True)
        independent = streamed_control(sample, candidate, trajectory)
        torch.testing.assert_close(independent, objective, atol=1e-9, rtol=0)
        independent.backward()
        for left, right in zip(control.parameters(), candidate.parameters()):
            compare_track("gradient", left.grad, right.grad)
        control_opt.step()
        candidate_opt.step()
        trajectory["updates"] += 1
        for left, right in zip(control.parameters(), candidate.parameters()):
            compare_track("weight", left, right)
            original = control_opt.state[left]
            chunked = candidate_opt.state[right]
            assert original["step"].item() == chunked["step"].item() == step + 1
            for name in ("exp_avg", "exp_avg_sq"):
                compare_track("moment", original[name], chunked[name])
    with torch.no_grad():
        serial, _ = loss(a, val, False)
        final, final_direct = loss(b, val, True)
        check("loss", serial, final)
        final_bpb = final.item() / math.log(2)
        unchanged, control_direct = loss(control, val, True)
        unchanged_ref, _ = loss(control, val, False)
        assert torch.isfinite(unchanged)
        torch.testing.assert_close(unchanged, unchanged_ref, atol=1e-8, rtol=0)
        candidate_val = streamed_control(val, candidate, trajectory)
        torch.testing.assert_close(candidate_val, unchanged_ref, atol=1e-9, rtol=0)
        assert trajectory["updates"] == 64
        assert trajectory["direct"] == trajectory["chunks"] > 0
        print({"seed": seed, "independent_adamw": trajectory,
               "candidate_bpb": candidate_val.item()/math.log(2)}, flush=True)
        streamed_val = streamed_control(val)
        torch.testing.assert_close(streamed_val, unchanged_ref, atol=1e-9, rtol=0)
        print({"seed": seed, "width7_audit": audit, "full_fallbacks": len(control_fallbacks),
               "streamed_validation_bpb": streamed_val.item()/math.log(2)}, flush=True)
        assert audit["batches"] == 64 and audit["direct"] == audit["chunks"] > 0
        control_bpb = unchanged.item() / math.log(2)
        print({"seed": seed, "fork_step": 32, "control_lr": 0.01,
               "control_fallback_steps": control_fallbacks,
               "control_validation_direct": control_direct,
               "control_bpb": control_bpb, "decayed_minus_control_bpb": final_bpb - control_bpb,
               "control_passes_original_gate": bool(not control_fallbacks and control_direct
                                                    and control_bpb < before)}, flush=True)
        print({"seed": seed, "train_direct": direct, "validation_direct": final_direct,
               "initial_bpb": before, "step32_bpb": after, "step96_bpb": final_bpb,
               "extension_lr": 0.001, "peak": peak}, flush=True)
        assert direct == 96, (seed, "training direct", direct)
        assert final_direct == 1, (seed, "validation fallback")
        assert final_bpb < before, (seed, "heldout BPB", before, final_bpb)
        # Compare irregular streaming boundaries against the serial oracle.
        oracle, _, terminal, _ = a(tokens, False)
        state = None
        pieces = []
        for part in tokens.split([1, 3, 0, 11, len(tokens) - 15]):
            out, flag, state, _ = b(part, True, state)
            assert flag == int(len(part) > 0)
            pieces.append(out)
        streamed = torch.cat(pieces)
        torch.testing.assert_close(streamed, oracle, atol=1e-9, rtol=0)
        torch.testing.assert_close(state, terminal, atol=1e-9, rtol=0)
        stream_error = (streamed - oracle).abs().max().item()
    print({"seed": seed, "paired_steps": 96, "step32_bpb": after,
           "step96_stream_error": stream_error,
           "params": sum(p.numel() for p in a.parameters()),
           "direct": direct, "initial_bpb": before, "final_bpb": final_bpb,
           "stream_grad_error": stream_grad_error, "peak": peak})


def run_integral_candidate(seed, device="cpu"):
    torch.manual_seed(seed + 1000)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed + 1000)
    model = IntegralCIMLM().to(device).double()
    torch.manual_seed(seed + 1000)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed + 1000)
    control = AffineControlLM().to(device).double()
    assert sum(p.numel() for p in model.parameters()) == sum(
        p.numel() for p in control.parameters())
    optimizers = [torch.optim.AdamW(candidate.parameters(), lr=.01)
                  for candidate in (model, control)]
    validation = batch(9000, device=device)
    before = loss(model, validation, True)[0].item() / math.log(2)
    control_before = loss(control, validation, True)[0].item() / math.log(2)
    for step in range(12):
        data = batch(step * 8, device=device)
        for optimizer, candidate in zip(optimizers, (model, control)):
            optimizer.zero_grad(set_to_none=True)
            objective, _ = loss(candidate, data, True)
            objective.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all()
                       for p in candidate.parameters())
            optimizer.step()
    after = loss(model, validation, True)[0].item() / math.log(2)
    control_after = loss(control, validation, True)[0].item() / math.log(2)

    tokens = validation[:-1]
    full_logits, _, _, _ = model(tokens, True)
    probe = torch.randn_like(full_logits)
    full_grads = torch.autograd.grad((full_logits * probe).sum(), tuple(model.parameters()))
    stream_grad_error = 0.
    for width in (1, 7, 13, 64):
        state = None
        chunks = []
        for token_chunk in tokens.split(width):
            logits, _, state, _ = model(token_chunk, True, state)
            chunks.append(logits)
        streamed_logits = torch.cat(chunks)
        torch.testing.assert_close(streamed_logits, full_logits, atol=1e-9, rtol=0)
        streamed_grads = torch.autograd.grad(
            (streamed_logits * probe).sum(), tuple(model.parameters()))
        for full, streamed in zip(full_grads, streamed_grads):
            torch.testing.assert_close(full, streamed, atol=1e-8, rtol=0)
            stream_grad_error = max(
                stream_grad_error, (full - streamed).abs().max().item())
    print({"candidate": "ANC-CIM", "control": "matched affine readout", "seed": seed,
           "params": sum(p.numel() for p in model.parameters()),
           "initial_bpb": before, "final_bpb": after,
           "control_initial_bpb": control_before, "control_final_bpb": control_after,
           "stream_grad_error": stream_grad_error}, flush=True)




def byte_alignment_probe(model, seed, original, device):
    """Weakly supervised contiguous copy. No parser or target length at inference."""
    import random

    def maps(count, held):
        rng = random.Random(seed + 10000 * int(held))
        result = []
        for _ in range(count):
            keys = rng.sample(range(5000, 10000) if held else range(1000, 5000), 9)
            digits = rng.randint(8, 10) if held else rng.randint(5, 7)
            vals = rng.sample(range(10**(digits-1), 10**digits), 9)
            facts = " ; ".join(f"K{k}=V{v}" for k, v in zip(keys, vals))
            for i in rng.sample(range(9), 2):
                result.append((f"<FACTS> {facts} <QUERY> retrieve K{keys[i]} <ANSWER>",
                               f"V{vals[i]}"))
        return result

    def features(prompts):
        raw = [p.encode() for p in prompts]
        length = max(map(len, raw))
        data = torch.tensor([list(p.rjust(length, b"\0")) for p in raw], device=device)
        history = nn.functional.pad(data, (6, 0)).unfold(1, 6, 1)[:, :-1]
        suffix = data[:, -16:]
        eq = history[:, :, :, None] == suffix[:, None, None, :]
        valid = data.ne(0)
        valid[:, -16:] = False
        return data, eq.flatten(2).float(), valid

    train = maps(96, False)
    data, x, valid = features([p for p, _ in train])
    # Derive training alignment from the occurrence of the full labelled string.
    starts = torch.tensor([data.size(1) - len(p) + p.index(v) for p, v in train],
                          device=device)
    byte_labels = [(ord(c), 0.) for _, v in train for c in v]
    byte_labels += [(ord(p[p.index(v) + len(v)]), 1.) for p, v in train]
    chars, labels = zip(*byte_labels)
    chars = torch.tensor(chars, device=device)
    labels = torch.tensor(labels, device=device)
    weights = nn.Parameter(torch.zeros(x.size(-1), device=device))
    stop = nn.Parameter(torch.zeros(256, device=device))
    opt = torch.optim.Adam([weights, stop], lr=.15)
    for _ in range(100):
        scores = (x @ weights).masked_fill(~valid, -torch.inf)
        loss = nn.functional.cross_entropy(scores, starts)
        loss = loss + nn.functional.binary_cross_entropy_with_logits(stop[chars], labels)
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def read(prompts):
        data, x, valid = features(prompts)
        pos = (x @ weights).masked_fill(~valid, -torch.inf).argmax(1)
        idx = pos[:, None] + torch.arange(16, device=device)
        stream = nn.functional.pad(data, (0, 16)).gather(1, idx)
        return stream.masked_fill(stop[stream] > 0, 10)

    @torch.no_grad()
    def fuse(prompts):
        # Group by prompt width before calling. No target bytes are fed.
        ids = torch.tensor([list(p.encode()) for p in prompts], device=device)
        logits, state = model(ids)
        output = []
        for column in read(prompts).T:
            bias = nn.functional.one_hot(column, 256) * 12.
            token = (logits[:, -1] + bias).argmax(1, keepdim=True)
            output.append(token)
            logits, state = model(token, state=state)
        return torch.cat(output, 1)

    def strings(rows):
        return [bytes(row).partition(b"\n")[0] if 10 in row else None
                for row in rows.cpu().tolist()]

    test = maps(512, True)
    hits, swapped = [], []
    for offset in range(0, len(test), 64):
        batch_items = test[offset:offset + 64]
        predictions = strings(read([p for p, _ in batch_items]))
        for i, prediction in enumerate(predictions):
            hits.append(prediction == batch_items[i][1].encode())
            swapped.append(prediction == batch_items[i ^ 1][1].encode())
    decoded = strings(fuse([item.prompt for item in original]))
    groups = {}
    for prompt, target in test:
        groups.setdefault(len(prompt), []).append((prompt, target))
    fused_hits = 0
    for group in groups.values():
        for offset in range(0, len(group), 32):
            items = group[offset:offset + 32]
            preds = strings(fuse([p for p, _ in items]))
            fused_hits += sum(pred == t.encode() for pred, (_, t) in zip(preds, items))
    return {
        "seed": seed, "updates": 100, "head_total": len(test), "head_hits": sum(hits),
        "pairs": sum(a and b for a, b in zip(hits[::2], hits[1::2])),
        "swapped_hits": sum(swapped), "original_fused_total": len(original),
        "original_fused_hits": sum(p == t.target.encode() for p, t in zip(decoded, original)),
        "long_fused_hits": fused_hits,
    }


def pointer_probe(model, train, test, device):
    """Frozen ANC + learned positional match weights on explicitly delimited records."""
    def features(prompt):
        facts, query = prompt.removeprefix("<FACTS> ").split(" <QUERY> retrieve ")
        query = query.removesuffix(" <ANSWER>")
        keys, values = zip(*(s.split("=") for s in facts.split(" ; ")))
        if any(len(k) != len(query) for k in keys):
            raise ValueError("paired pointer requires equal key widths")
        matches = [[a == b for a, b in zip(k, query)] for k in keys]
        return (torch.tensor(matches, dtype=torch.double, device=device),
                torch.tensor([list((v + "\n").encode()) for v in values], device=device))

    def tokens(s):
        return torch.tensor([list(s.encode())], device=device)

    model.eval()
    with torch.no_grad():
        base, targets = [], []
        for item in train:
            target = tokens(item.target + "\n")[0]
            logits = model(tokens(item.prompt + item.target))[0]
            base.append(logits[0, -len(target):])
            targets.append(target)
        base = torch.stack(base)
        targets = torch.stack(targets)
        x, ids = map(torch.stack, zip(*(features(t.prompt) for t in train)))
    weights = nn.Parameter(x.new_zeros(x.size(-1)))
    gain = nn.Parameter(x.new_zeros(()))
    opt = torch.optim.Adam([weights, gain], lr=0.15)
    for _ in range(160):
        prob = (x @ weights).softmax(1)
        mass = torch.zeros_like(base).scatter_add(
            2, ids.transpose(1, 2), prob[:, None, :].expand(-1, ids.size(2), -1))
        loss = nn.functional.cross_entropy((base + gain * mass).flatten(0, 1), targets.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def decode(prompt, rotate):
        match, values = features(prompt)
        prob = (match @ weights).softmax(0)
        if rotate:
            values = values.roll(1, 0)
        logits, state = model(tokens(prompt))
        result = []
        for column in values.T:
            scores = logits[0, -1].scatter_add(0, column, gain * prob)
            token = int(scores.argmax())
            if token == 10:
                break
            result.append(token)
            logits, state = model(torch.tensor([[token]], device=device), state=state)
        return bytes(result)

    report = {"updates": 160, "gain": gain.item(), "weights": weights.detach().tolist()}
    for name, rotate in (("aligned", False), ("rotated", True)):
        hits = [decode(t.prompt, rotate) == t.target.encode() for t in test]
        report[name] = [sum(hits), sum(a and b for a, b in zip(hits[::2], hits[1::2]))]
    return report


def run_task_adapter_contract(device="cpu"):
    import sys
    from pathlib import Path

    source_root = Path(__file__).resolve().parents[1] / "src"
    sys.path.insert(0, str(source_root))
    from train_task_model import evaluate, example_loss, generate

    from agi_ai.benchmark import delayed_retrieval, paired_retrieval

    torch.manual_seed(311)
    if device == "cuda":
        torch.cuda.manual_seed_all(311)
    tokens = torch.randint(0, 256, (2, 9), dtype=torch.long, device=device)
    models = [
        ANCTaskAdapter().to(device),
        ANCTaskAdapter(integral_memory=True).to(device),
        ANCTaskAdapter(affine_control=True).to(device),
    ]
    parameter_counts = [sum(parameter.numel() for parameter in model.parameters())
                        for model in models]
    assert parameter_counts[1] == parameter_counts[2]
    task = delayed_retrieval(311, 1, "train")[0]
    for model in models:
        task_loss = example_loss(model, task, torch.device(device))
        assert torch.isfinite(task_loss)
        task_loss.backward()
        model.zero_grad(set_to_none=True)
        logits, state = model(tokens)
        assert logits.shape == (2, 9, 256)
        next_logits, _next_state = model(tokens[:, :1], state=state)
        assert next_logits.shape == (2, 1, 256)
        assert torch.isfinite(next_logits).all()
        objective = logits.square().mean()
        objective.backward()
        assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                   for parameter in model.parameters())

    train_examples, ood_examples = paired_retrieval(311)

    @torch.no_grad()
    def mean_loss(net):
        return torch.stack([example_loss(net, item, torch.device(device))
                            for item in train_examples]).mean().item()

    @torch.no_grad()
    def paired_hits(net, examples):
        net.eval()
        hits = [generate(net, item.prompt, torch.device(device), 8) == item.target
                for item in examples]
        return sum(a and b for a, b in zip(hits[::2], hits[1::2]))

    pilot_results = {}
    for pilot_seed in (17, 29, 43):
        pilot_results[str(pilot_seed)] = {}
        for name, affine_control in (("ANC-CIM", False), ("ANC-affine-control", True)):
            torch.manual_seed(pilot_seed)
            if device == "cuda":
                torch.cuda.manual_seed_all(pilot_seed)
            model = ANCTaskAdapter(integral_memory=not affine_control,
                                   affine_control=affine_control).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            initial_loss = mean_loss(model)
            for step in range(200):
                optimizer.zero_grad(set_to_none=True)
                loss = example_loss(model, train_examples[step % len(train_examples)],
                                    torch.device(device))
                loss.backward()
                optimizer.step()
            final_loss = mean_loss(model)
            if not affine_control:
                print("byte_alignment", byte_alignment_probe(
                    model, pilot_seed, ood_examples, device), flush=True)
                print("structured_pointer", pilot_seed,
                      pointer_probe(model, train_examples, ood_examples, device), flush=True)
            pilot_results[str(pilot_seed)][name] = {
                "protocol": "paired-retrieval-v2",
                "ood_pairs_correct": paired_hits(model, ood_examples),
                "ood_pairs_total": 4,
                "train": evaluate(model, train_examples, torch.device(device), 8),
                "ood": evaluate(model, ood_examples, torch.device(device), 8),
                "updates": 200,
                "training_examples": len(train_examples),
                "initial_loss_nats_per_byte": initial_loss,
                "final_loss_nats_per_byte": final_loss,
            }
    print({"task_adapter": "ANC, ANC-CIM, and matched control",
           "parameter_counts": parameter_counts, "device": device, "stream": True,
           "delayed_retrieval_pilot": pilot_results}, flush=True)


if __name__ == '__main__':
    import os
    torch.set_num_threads(1)
    if os.environ.get("ANC_CUDA_CONTRACT") == "1":
        assert torch.cuda.is_available(), "CUDA contract requested without CUDA"
        for seed in (17, 29, 43):
            run(seed, device="cuda")
            run_integral_candidate(seed, device="cuda")
        run_task_adapter_contract(device="cuda")
    else:
        for seed in (17, 29, 43):
            run(seed)
            run_integral_candidate(seed)
        run_task_adapter_contract()
