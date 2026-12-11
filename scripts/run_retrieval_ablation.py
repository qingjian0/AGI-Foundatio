"""Inference-integrated locator and source-span pointer-copy ablation."""
from __future__ import annotations
import argparse, json, random, sys, time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from torch import nn
from agi_ai.architecture_modules import instantiate_candidate
from agi_ai.benchmark import TaskExample
from scripts.compile_architecture_candidates import compile_portfolio
from scripts.generate_architecture_candidates import generate_candidates
from scripts.run_g1_candidate import encode, generate
from scripts.run_retrieval_diagnostic import build_retrieval_examples

ARMS = ("B0", "B1", "B2", "B3")
SEEDS = (17, 29, 43)
MAX_VALUE_BYTES = 6


class RetrievalHeads(nn.Module):
    """Predict fact index, source span start/length, and copy-vs-generate route."""
    def __init__(self, width: int, max_facts: int = 12, max_value_bytes: int = MAX_VALUE_BYTES):
        super().__init__()
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.position = nn.Linear(width, max_facts)
        self.length = nn.Linear(width, max_value_bytes)
        self.route = nn.Linear(width, 2)

    def forward(self, hidden: torch.Tensor, prompt_length: int):
        if prompt_length < 1 or hidden.shape[1] < prompt_length:
            raise ValueError("invalid prompt length")
        prompt_hidden = hidden[:, :prompt_length]
        query = self.query(prompt_hidden[:, -1])
        keys = self.key(prompt_hidden)
        pointer = torch.einsum("bd,btd->bt", query, keys) / (hidden.shape[-1] ** 0.5)
        return self.position(query), pointer, self.length(query), self.route(query)


def add_unknown_examples(rows, seed=0):
    """Add one absent-key negative per positive, choosing only keys absent from that prompt."""
    if not rows:
        return []
    split = rows[0].split
    rng = random.Random(seed + (0 if split == "train" else 1_000_003))
    unknown = []
    for row in rows:
        facts_text = row.prompt.split("F:", 1)[1].split(";Q=", 1)[0]
        present_keys = {fact.split("=", 1)[0] for fact in facts_text.split(";")}
        missing_keys = [key for key in "0123456789ABCDEF" if key not in present_keys]
        absent_key = rng.choice(missing_keys)
        prompt = row.prompt.rsplit(";Q=", 1)[0] + f";Q={absent_key} <A>"
        metadata = dict(row.metadata)
        metadata.update({"target_index": "-1", "target_value": "",
                         "answerable": "false", "absent_query_key": absent_key})
        unknown.append(TaskExample(row.task, row.split, prompt, "UNKNOWN", metadata))
    return list(rows) + unknown

def select_valid_pointer_start(pointer_logits: torch.Tensor, length: int) -> int:
    if pointer_logits.ndim != 1 or length < 1 or length > pointer_logits.numel():
        raise ValueError("invalid pointer score vector or copy length")
    scores = pointer_logits.clone()
    scores[pointer_logits.numel() - length + 1:] = float("-inf")
    return int(scores.argmax().item())


def decode_pointer_copy(prompt: str, start: int, length: int) -> str:
    source = prompt.encode("utf-8")
    if start < 0 or length < 1 or start + length > len(source):
        raise ValueError("pointer span is outside the source prompt")
    return source[start:start + length].decode("utf-8", errors="replace")


def decode_pointer_copy(prompt: str, start: int, length: int) -> str:
    source = prompt.encode("utf-8")
    if start < 0 or length < 1 or start + length > len(source):
        raise ValueError("pointer span is outside the source prompt")
    return source[start:start + length].decode("utf-8", errors="replace")


def target_copy_positions(prompt: str, target_value: str) -> list[int]:
    """Return UTF-8 byte offsets for the unique target value in the source prompt."""
    raw, value = prompt.encode("utf-8"), target_value.encode("utf-8")
    start = raw.find(value)
    if start < 0 or raw.find(value, start + 1) >= 0:
        raise ValueError("target value must occur exactly once in source prompt")
    return list(range(start, start + len(value)))


def _hidden_and_logits(model: nn.Module, sequence: torch.Tensor):
    captured = []
    hook = model.output_norm.register_forward_hook(
        lambda _module, _inputs, output: captured.append(output)
    )
    try:
        logits = model(sequence)
    finally:
        hook.remove()
    if len(captured) != 1:
        raise RuntimeError("expected exactly one output_norm activation")
    return captured[0], logits


def compute_example_loss(model, heads, example, arm, device,
                         localization_weight=0.1, pointer_weight=0.1, route_weight=0.05):
    prompt = encode(example.prompt, device)
    target = encode(example.target + "\n", device)
    sequence = torch.cat((prompt, target[:-1])).unsqueeze(0)
    hidden, logits = _hidden_and_logits(model, sequence)
    prompt_length = prompt.numel()
    selected = logits[0, prompt_length - 1:prompt_length - 1 + target.numel()]
    ar_loss = F.cross_entropy(selected, target)
    zero = ar_loss.new_zeros(())
    loc_loss = pointer_loss = length_loss = route_loss = zero
    if arm != "B0":
        position_logits, pointer_logits, length_logits, route_logits = heads(hidden, prompt_length)
        answerable = example.metadata.get("answerable", "true") == "true"
        if answerable:
            label = torch.tensor([int(example.metadata["target_index"])], device=device)
            loc_loss = F.cross_entropy(position_logits, label)
            if arm in {"B2", "B3"}:
                positions = target_copy_positions(example.prompt, example.metadata["target_value"])
                start_label = torch.tensor([positions[0]], device=device)
                length_label = torch.tensor([len(positions) - 1], device=device)
                pointer_loss = F.cross_entropy(pointer_logits, start_label)
                length_loss = F.cross_entropy(length_logits, length_label)
        if arm == "B3":
            route_label = torch.tensor([1 if answerable else 0], dtype=torch.long, device=device)
            route_loss = F.cross_entropy(route_logits, route_label)
    total = ar_loss
    if arm != "B0":
        total = total + localization_weight * loc_loss
    if arm in {"B2", "B3"}:
        total = total + pointer_weight * (pointer_loss + length_loss)
    if arm == "B3":
        total = total + route_weight * route_loss
    return total, {"autoregressive": float(ar_loss.detach()),
                   "localization": float(loc_loss.detach()),
                   "pointer_start": float(pointer_loss.detach()),
                   "pointer_length": float(length_loss.detach()),
                   "route": float(route_loss.detach())}


@torch.no_grad()
def predict(model, heads, prompt, arm, device, max_new_bytes=12):
    if arm == "B0":
        return generate(model, prompt, device, max_new_bytes)[0], "autoregressive"
    prompt_ids = encode(prompt, device).unsqueeze(0)
    hidden, _ = _hidden_and_logits(model, prompt_ids)
    position_logits, pointer_logits, length_logits, route_logits = heads(hidden, prompt_ids.shape[1])
    position = int(position_logits[0].argmax().item())
    if arm == "B1":
        generated = generate(model, prompt, device, max_new_bytes)[0]
        if generated == "UNKNOWN":
            return generated, "autoregressive-unknown"
        value = generated.split("V", 1)[-1] if "V" in generated else ""
        return f"P{position:X}V{value}", "locator+autoregressive"
    route = int(route_logits[0].argmax().item()) if arm == "B3" else 1
    if route == 1:
        length = int(length_logits[0].argmax().item()) + 1
        start = select_valid_pointer_start(pointer_logits[0], length)
        copied = decode_pointer_copy(prompt, start, length)
        return f"P{position:X}V{copied}", "pointer-copy"
    generated = generate(model, prompt, device, max_new_bytes)[0]
    if generated == "UNKNOWN":
        return generated, "autoregressive-unknown"
    value = generated.split("V", 1)[-1] if "V" in generated else ""
    return f"P{position:X}V{value}", "locator+autoregressive"


def evaluate(model, heads, examples, arm, device):
    counts, routes = defaultdict(lambda: [0, 0, 0, 0, 0, 0]), defaultdict(int)
    answerable_total = unknown_total = unknown_correct = 0
    for row in examples:
        prediction, route = predict(model, heads, row.prompt, arm, device)
        key = "/".join((row.metadata["fact_count"], row.metadata["target_position"],
                        row.metadata["value_length"]))
        answerable = row.metadata.get("answerable", "true") == "true"
        counts[key][0] += int(prediction == row.target)
        counts[key][3] += 1
        if answerable:
            answerable_total += 1
            counts[key][1] += int(prediction.startswith(f"P{int(row.metadata['target_index']):X}V"))
            counts[key][2] += int(prediction.split("V", 1)[-1] == row.metadata["target_value"])
            counts[key][4] += 1
        else:
            unknown_total += 1
            unknown_correct += int(prediction == "UNKNOWN")
            counts[key][5] += int(prediction == "UNKNOWN")
        routes[route] += 1
    total = len(examples)
    return {
        "examples": total,
        "joint_exact_match": sum(v[0] for v in counts.values()) / total,
        "key_localization_accuracy": sum(v[1] for v in counts.values()) / max(1, answerable_total),
        "value_copy_exact_match": sum(v[2] for v in counts.values()) / max(1, answerable_total),
        "unknown_accuracy": unknown_correct / max(1, unknown_total),
        "answerable_examples": answerable_total, "unknown_examples": unknown_total,
        "route_counts": dict(routes),
        "by_condition": {key: {
            "joint_exact_match": v[0] / v[3],
            "key_localization_accuracy": v[1] / max(1, v[4]),
            "value_copy_exact_match": v[2] / max(1, v[4]),
            "unknown_correct": v[5], "examples": v[3],
        } for key, v in sorted(counts.items())},
    }

def run(arm, seed, steps=50, batch_size=4, examples_per_condition=8,
        localization_weight=0.1, pointer_weight=0.1, route_weight=0.05):
    if arm not in ARMS or seed not in SEEDS or min(steps, batch_size, examples_per_condition) < 1:
        raise ValueError("invalid arm, seed, or run dimensions")
    if min(localization_weight, pointer_weight, route_weight) < 0:
        raise ValueError("loss weights must be non-negative")
    random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(1)
    device = torch.device("cpu")
    candidate = next(row for row in compile_portfolio(generate_candidates())
                     if row["candidate_id"] == "EPI-005")
    model = instantiate_candidate(candidate).to(device)
    heads = RetrievalHeads(model.width).to(device)
    train = add_unknown_examples(build_retrieval_examples(seed, "train", examples_per_condition), seed)
    ood = add_unknown_examples(build_retrieval_examples(seed, "ood", examples_per_condition), seed)
    context = int(model.context_length)
    if max(len(row.prompt.encode("utf-8")) for row in train + ood) > context:
        raise ValueError("prompt exceeds model context")
    params = list(model.parameters()) + (list(heads.parameters()) if arm != "B0" else [])
    optimizer = torch.optim.AdamW(params, lr=1e-3)
    model.train()
    if arm != "B0": heads.train()
    losses, started = [], time.perf_counter()
    for step in range(steps):
        batch = random.choices(train, k=batch_size)
        optimizer.zero_grad(set_to_none=True)
        loss = torch.stack([compute_example_loss(model, heads, row, arm, device,
                                                 localization_weight, pointer_weight, route_weight)[0]
                            for row in batch]).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    elapsed = time.perf_counter() - started
    model.eval(); heads.eval()
    train_metrics = evaluate(model, heads, train, arm, device)
    ood_metrics = evaluate(model, heads, ood, arm, device)
    return {
        "schema_version": "retrieval-ablation-inference-v2", "candidate_id": "EPI-005",
        "arm": arm, "seed": seed,
        "protocol": {"steps": steps, "batch_size": batch_size,
                     "examples_per_condition": examples_per_condition, "conditions": 27,
                     "train_examples": len(train), "ood_examples": len(ood), "unknown_examples_per_split": len(train) // 2,
                     "localization_weight": localization_weight, "pointer_weight": pointer_weight,
                     "route_weight": route_weight},
        "base_parameters": model.trainable_parameter_count(),
        "auxiliary_parameters": sum(p.numel() for p in heads.parameters() if p.requires_grad)
                                if arm != "B0" else 0,
        "train": train_metrics, "ood": ood_metrics,
        "optimization": {"seconds": elapsed, "first_loss": losses[0], "last_loss": losses[-1]},
        "warning": "Synthetic mechanism experiment; not a general language capability score.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--examples-per-condition", type=int, default=8)
    parser.add_argument("--localization-weight", type=float, default=0.1)
    parser.add_argument("--pointer-weight", type=float, default=0.1)
    parser.add_argument("--route-weight", type=float, default=0.05)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.arm, args.seed, args.steps, args.batch_size, args.examples_per_condition,
                 args.localization_weight, args.pointer_weight, args.route_weight)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"arm": args.arm, "seed": args.seed,
                      "ood_joint": result["ood"]["joint_exact_match"],
                      "ood_copy": result["ood"]["value_copy_exact_match"]}), flush=True)


if __name__ == "__main__":
    main()
