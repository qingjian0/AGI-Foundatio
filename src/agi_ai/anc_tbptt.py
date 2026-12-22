"""Streaming next-byte training for ScalableANC with explicit TBPTT boundaries."""
import torch
import torch.nn.functional as F


def detach_state(state):
    if state is None:
        return None
    if isinstance(state, torch.Tensor):
        return state.detach()
    if isinstance(state, tuple):
        return tuple(detach_state(s) for s in state)
    raise TypeError("unsupported state type")


def document_chunks(tokens, length):
    """Each target is consumed once; adjacent chunks share one boundary token."""
    if tokens.ndim != 2 or length < 1:
        raise ValueError("expected batch-by-time tokens and positive length")
    for start in range(0, tokens.shape[1] - 1, length):
        yield tokens[:, start:start + length + 1]


def train_document(model, optimizer, tokens, length, clip=1.0):
    """Reset state per document; carry detached state between optimizer updates."""
    model.train()
    state = None
    total = 0.0
    count = 0
    steps = 0
    for chunk in document_chunks(tokens, length):
        optimizer.zero_grad(set_to_none=True)
        logits, state = model(chunk[:, :-1], state)
        targets = chunk[:, 1:]
        loss = F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1))
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
        state = detach_state(state)
        optimizer.step()
        total += loss.item() * targets.numel()
        count += targets.numel()
        steps += 1
    return {"nats": total / max(count, 1), "tokens": count, "steps": steps}


@torch.no_grad()
def evaluate_document(model, tokens, length):
    """Fixed-weight streaming evaluation; reset at document boundaries."""
    model.eval()
    state = None
    total = 0.0
    count = 0
    for chunk in document_chunks(tokens, length):
        logits, state = model(chunk[:, :-1], state)
        targets = chunk[:, 1:]
        total += F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1), reduction="sum").item()
        count += targets.numel()
    return {"nats": total / max(count, 1), "tokens": count}
