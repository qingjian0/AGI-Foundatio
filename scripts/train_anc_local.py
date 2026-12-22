"""Train ANC on a local byte corpus with deterministic batch replay."""
import argparse
import hashlib
import json
import math
import mmap
import os
import tempfile
import time

import torch
from torch.nn import functional as F

from scripts.anc_tree_lm import ANCTaskAdapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True)
    parser.add_argument("--eval-text", help="independent held-out document")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--architecture", choices=("base", "integral", "affine", "stable", "scalable"), default="base")
    parser.add_argument("--backend", choices=("autograd", "serial-adjoint", "certified-adjoint"), default="autograd")
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--group-dim", type=int, default=8)
    parser.add_argument("--memory-dim", type=int, default=8)
    parser.add_argument("--memory-backend", choices=("serial", "affine", "chunked", "rls", "diagonal", "diagonal-chunked"), default="serial")
    parser.add_argument("--memory-block-size", type=int, default=32)
    parser.add_argument("--stateless-memory", action="store_true")
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=50)
    args = parser.parse_args()
    if min(args.steps, args.length, args.batch, args.checkpoint_every) < 1:
        parser.error("steps, length and batch must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("lr must be finite and positive")
    if args.backend != "autograd" and args.architecture != "scalable":
        parser.error("custom adjoint requires scalable architecture")
    if args.memory_block_size < 1:
        parser.error("memory block size must be positive")
    if args.memory_backend != "serial" and (args.architecture != "scalable" or args.memory_dim < 1):
        parser.error("parallel memory requires scalable architecture with memory")
    if args.stateless_memory and (args.architecture != "scalable" or args.memory_dim < 1):
        parser.error("stateless memory requires scalable architecture with memory")
    with open(args.text, "rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        size = os.fstat(stream.fileno()).st_size
    split = int(size * 0.9)
    if min(split, size - split) <= args.length:
        parser.error("corpus too short for separate train and validation windows")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    with open(args.text, "rb") as stream, mmap.mmap(
        stream.fileno(), 0, access=mmap.ACCESS_READ
    ) as data:

        def windows(starts):
            return torch.tensor(
                [list(data[int(s):int(s) + args.length + 1]) for s in starts],
                dtype=torch.long,
            )
        rng = torch.Generator().manual_seed(args.seed)
        if args.architecture == "scalable":
            from agi_ai.anc_scalable import ScalableANC

            model = ScalableANC(args.width, args.layers, args.group_dim,
                                args.memory_dim).to(args.device)
            model.use_serial_adjoint(args.backend == "serial-adjoint")
            if args.backend == "certified-adjoint":
                model.use_certified_adjoint()
            if args.memory_backend in ("rls", "diagonal", "diagonal-chunked"):
                if args.stateless_memory:
                    parser.error("ridge memory requires historical state")
                for block in model.blocks:
                    block.memory.rls_memory = args.memory_backend == "rls"
                    block.memory.diagonal_memory = args.memory_backend != "rls"
                    block.memory.diagonal_chunked = args.memory_backend == "diagonal-chunked"
                    block.memory.chunk_size = args.memory_block_size
            else:
                model.use_memory_backend(args.memory_backend, args.memory_block_size)
            for block in model.blocks:
                if block.memory is not None:
                    block.memory.stateless_control = args.stateless_memory
        else:
            model = ANCTaskAdapter(integral_memory=args.architecture == "integral",
                                   affine_control=args.architecture == "affine",
                                   stable_memory=args.architecture == "stable").to(args.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        contract = (digest, args.length, args.batch, args.seed, args.device, args.architecture, args.lr,
                    str(torch.__version__), tuple((k, tuple(v.shape), str(v.dtype))
                    for k, v in model.state_dict().items()))
        if args.backend != "autograd":
            contract += (args.backend,)
        if args.stateless_memory:
            contract += ("stateless-memory",)
        if args.memory_backend != "serial":
            contract += ("memory-backend", args.memory_backend, args.memory_block_size)
        eval_digest = None
        if args.eval_text:
            with open(args.eval_text, "rb") as heldout:
                eval_raw = heldout.read()
            eval_digest = hashlib.sha256(eval_raw).hexdigest()
            if eval_digest == digest or len(eval_raw) <= args.length:
                parser.error("independent evaluation text must differ and exceed context length")
            contract += ("eval-text", eval_digest)
        if args.streaming and args.architecture != "scalable":
            parser.error("streaming requires scalable architecture")
        if args.streaming:
            contract += ("streaming-v2",)
        state = None
        cursor = 0
        step = 0
        if args.resume:
            ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            if ck["contract"] != contract:
                raise ValueError("checkpoint corpus or configuration mismatch")
            model.load_state_dict(ck["model"])
            optimizer.load_state_dict(ck["optimizer"])
            rng.set_state(ck["rng"])
            step = ck["step"]
            if args.streaming:
                cursor = ck["cursor"]
                def move(s):
                    return tuple(move(x) for x in s) if isinstance(s, tuple) else s.to(args.device) if isinstance(s, torch.Tensor) else s
                state = move(ck["state"])
            torch.set_rng_state(ck["torch_rng"])
            if torch.device(args.device).type == "cuda":
                torch.cuda.set_rng_state_all(ck["cuda_rng"])

        def save_checkpoint():
            directory = os.path.dirname(os.path.abspath(args.checkpoint))
            fd, temporary = tempfile.mkstemp(dir=directory, suffix=".pt")
            try:
                with os.fdopen(fd, "wb") as stream:
                    torch.save({"contract": contract, "step": step,
                                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                "state": state, "cursor": cursor,
                                "rng": rng.get_state(), "torch_rng": torch.get_rng_state(),
                                "cuda_rng": torch.cuda.get_rng_state_all() if torch.device(args.device).type == "cuda" else []}, stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, args.checkpoint)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)

        def loss_for(tokens):
            logits, _ = model(tokens[:, :-1].to(args.device))
            return F.cross_entropy(logits.reshape(-1, 256), tokens[:, 1:].reshape(-1).to(args.device))

        validation_starts = [split + (size - args.length - 1 - split) * i // 15
                             for i in range(16)]
        validation = windows(validation_starts)
        if args.eval_text:
            validation = torch.tensor([list(eval_raw[s:s + args.length + 1])
                for s in [(len(eval_raw) - args.length - 1) * i // 15 for i in range(16)]], dtype=torch.long)
        def evaluate():
            was_training = model.training
            cpu_rng = torch.get_rng_state()
            cuda_rng = torch.cuda.get_rng_state_all() if torch.device(args.device).type == "cuda" else []
            try:
                model.eval()
                with torch.no_grad():
                    result = float(loss_for(validation))
                if not math.isfinite(result):
                    raise FloatingPointError("nonfinite validation loss")
                return result
            finally:
                torch.set_rng_state(cpu_rng)
                if cuda_rng:
                    torch.cuda.set_rng_state_all(cuda_rng)
                model.train(was_training)

        initial = evaluate()
        model.train()
        started = time.perf_counter()
        trained_bytes = 0
        for _ in range(args.steps):
            optimizer.zero_grad(set_to_none=True)
            if args.streaming:
                from agi_ai.anc_tbptt import detach_state
                lane = split // args.batch
                if lane <= args.length:
                    raise ValueError("streaming lanes too short")
                if cursor >= lane - 1:
                    cursor = 0
                    state = None
                span = min(args.length, lane - 1 - cursor)
                tokens = torch.tensor([list(data[i * lane + cursor:i * lane + cursor + span + 1]) for i in range(args.batch)], dtype=torch.long, device=args.device)
                logits, state = model(tokens[:, :-1], state)
                loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].reshape(-1))
                state = detach_state(state)
                cursor += span
            else:
                starts = torch.randint(split - args.length, (args.batch,), generator=rng)
                tokens = windows(starts)
                loss = loss_for(tokens)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite training loss")
            trained_bytes += tokens[:, 1:].numel()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if step % args.checkpoint_every == 0:
                save_checkpoint()
        elapsed = time.perf_counter() - started
        final = evaluate()
        save_checkpoint()
    print(json.dumps({"step": step, "architecture": args.architecture,
                      "backend": args.backend, "memory_backend": args.memory_backend,
                      "memory_block_size": args.memory_block_size, "stateless_memory": args.stateless_memory,
                      "parameters": sum(p.numel() for p in model.parameters()), "validation_initial_nats": initial,
                      "validation_final_nats": final, "validation_final_bits_per_byte": final / math.log(2),
                      "training_bytes_per_second": trained_bytes / max(elapsed, 1e-9),
                      "corpus_sha256": digest, "eval_sha256": eval_digest}))


if __name__ == "__main__":
    main()
