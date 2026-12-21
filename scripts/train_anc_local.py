"""Train ANC on a local byte corpus with deterministic batch replay."""
import argparse
import hashlib
import json

import torch
from torch.nn import functional as F

from scripts.anc_tree_lm import ANCTaskAdapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.length, args.batch) < 1:
        parser.error("steps, length and batch must be positive")
    with open(args.text, "rb") as stream:
        raw = stream.read()
    digest = hashlib.sha256(raw).hexdigest()
    split = int(len(raw) * 0.9)
    if min(split, len(raw) - split) <= args.length:
        parser.error("corpus too short for separate train and validation windows")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    data = torch.tensor(list(raw), dtype=torch.long)
    train, valid = data[:split], data[split:]
    rng = torch.Generator().manual_seed(args.seed)
    model = ANCTaskAdapter().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    contract = (digest, args.length, args.batch, args.seed, args.device)
    step = 0
    if args.resume:
        ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if ck["contract"] != contract:
            raise ValueError("checkpoint corpus or configuration mismatch")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        rng.set_state(ck["rng"])
        step = ck["step"]

    def loss_for(tokens):
        logits, _ = model(tokens[:, :-1].to(args.device))
        return F.cross_entropy(logits.reshape(-1, 256), tokens[:, 1:].reshape(-1).to(args.device))

    offsets = torch.arange(args.length + 1)
    validation = valid[offsets].unsqueeze(0)
    model.eval()
    with torch.no_grad():
        initial = float(loss_for(validation))
    model.train()
    for _ in range(args.steps):
        starts = torch.randint(len(train) - args.length, (args.batch,), generator=rng)
        tokens = train[starts[:, None] + offsets]
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(tokens)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1
    model.eval()
    with torch.no_grad():
        final = float(loss_for(validation))
    torch.save({"contract": contract, "step": step, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "rng": rng.get_state()}, args.checkpoint)
    print(json.dumps({"step": step, "validation_initial_nats": initial,
                      "validation_final_nats": final, "corpus_sha256": digest}))


if __name__ == "__main__":
    main()
