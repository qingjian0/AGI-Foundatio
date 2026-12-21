"""CPU real-text study: time crossing or context ablation with identical target bytes.

Matched mode uses 48 updates, the same 32 suffix labels per update, and up to
96 extra causal prefix bytes; loss gradients can propagate through that prefix.
Fixed evaluation contexts and heldout panels are shared across all arms.
The extra prefix costs compute, so label matching does not match compute.
"""

import argparse
import gc
import hashlib
import json
import math
import re
import time
from itertools import product
from pathlib import Path

import torch
from torch.nn import functional as F

from agi_ai.transformer_family import TransformerFamilyModel
from scripts import study_anc_omega_cpython_byte as pilot

SEEDS = (211, 307, 401)
STEPS = (128, 640, 1152, 1664) + tuple(2176 + 192*i for i in range(12)) + tuple(4480 + 192*i for i in range(32))
RATES = {"anc_omega": 3e-5, "transformer": 1e-4}
UPDATE_BUDGET_SECONDS = 24.0
MATCHED_STEPS = 48
MATCHED_TARGETS = 32
TRAIN_CONTEXTS = (32, 128)
STEPS += tuple(11008 + 144*i for i in range(16))
CHAPTER_EXTENSION = [("train", "modules", "errors")[i % 3] for i in range(16)]
TRAIN_EXPANSION = {
    "modules": ("Doc/tutorial/modules.rst", "0316239e776a95b08d39adbcc89741f43d44b098"),
    "errors": ("Doc/tutorial/errors.rst", "24fa01428fd0c081581fe4e0164229edc1446deb"),
}
CHAPTER_PLAN = ["train"] * 16 + [
    ("train", "modules", "errors")[i % 3] for i in range(32)
]

DEV = ("Doc/tutorial/controlflow.rst", "fd765e58ff2485ec0b2c2d79372a2f92984d05ab")
HOLDOUT = ("doc/src/manual/variables.md", "cffc1f9bc82ef13259409bf9f086b09212088e52")
HOLDOUT_SOURCE = "JuliaLang/julia@c769e659c441ccb3f26352557cf13cfb81409b5e"
JULIA_ARRAYS = ("doc/src/manual/arrays.md", "6bfc3bf693bc609853b458576ad03949e15e34ff")
RUST_ENUMS = ("src/ch06-01-defining-an-enum.md", "74e460d1e464693be3c7b9246b38d66489aa0aae")
RUST_SOURCE = "rust-lang/book@c976903459e37407cfa6964530ea3469957b3549"
SPAN = (512, 769)
EXTERNAL_SPAN = (2304, 3329)
SPANS = {"dev": SPAN, "holdout": SPAN, "julia_arrays": (3328, 4353),
         "rust_enums": EXTERNAL_SPAN}


PREFIX_SOURCES = {
    "julia_types": ("doc/src/manual/types.md", "e436aecbb240fd4c0e1aa44ccdc2929eb8a84ec2"),
    "rust_traits": ("src/ch10-02-traits.md", "1698cda0d3eeba1fb6197887316d0fa62cab445e"),
}


def prefix_windows(document, training):
    """Select eight windows by source metadata and exact overlap only."""
    output = []
    for offset in range(1024, len(document) - 159, 192):
        span = document[offset:offset + 160]
        if any(span[i:i + 32] in text for text in training for i in range(129)):
            continue
        control_offset = offset - 512
        control = document[control_offset:control_offset + 96]
        if control == span[:96] or any(
            control[i:i + 32] in text for text in training for i in range(65)
        ):
            continue
        output.append((offset, span, control_offset, control))
        if len(output) == 8:
            return output
    raise ValueError("not enough exact-overlap-free heldout windows")


@torch.no_grad()
def score_prefix(model, probes):
    model.eval()
    result = {}
    for name, windows in probes.items():
        terms = {key: [] for key in ("true", "nonlocal", "short")}
        for _, span, _, control in windows:
            clean = span[:96]
            local = span[96:128]
            labels = span[128:160]
            variants = {"true": clean + local, "nonlocal": control + local,
                        "short": local}
            target = torch.tensor(list(labels), dtype=torch.long)
            for key, history in variants.items():
                assert history[-32:] == local
                ids = torch.tensor(list(history + labels[:-1]), dtype=torch.long).unsqueeze(0)
                logits = model(ids)[0, -32:]
                assert logits.shape == (32, 256)
                terms[key].append(float(F.cross_entropy(logits, target, reduction="sum"))
                                  / (math.log(2) * 32))
        result[name] = {key: {"bpb": math.fsum(values) / len(values), "by_window": values}
                        for key, values in terms.items()}
    return result



@torch.no_grad()
def score_dependency(model, cases):
    """Score stable symbol binding under a matched swap; not natural-language accuracy."""
    model.eval()
    records = []
    for label, pair, prompts in cases:
        matrix = []
        for prompt in prompts:
            row = []
            for answer in pair:
                seq = torch.tensor(list(prompt + answer[:-1]), dtype=torch.long)[None]
                target = torch.tensor(list(answer), dtype=torch.long)
                logits = model(seq)[0, -len(answer):]
                if logits.shape != (len(answer), 256) or not torch.isfinite(logits).all():
                    raise ValueError("invalid dependency probe logits")
                row.append(float(F.cross_entropy(logits, target, reduction="sum")))
            matrix.append(row)
        margin_a = matrix[0][1] - matrix[0][0]
        margin_b = matrix[1][0] - matrix[1][1]
        records.append({"case": label, "nll": matrix, "matched_margins": [margin_a, margin_b],
                        "strict_swap": margin_a > 0 and margin_b > 0,
                        "target_start": len(prompts[0]), "target_bytes": len(pair[0]),
                        "common_nearest_sha256": hashlib.sha256(prompts[0][-32:]).hexdigest(),
                        "interaction": (margin_a + margin_b) / 2})
    return records


def dependency_cases(doc):
    # Choices fixed before looking at model output; admit only documented spellings.
    sources = [(b"Int32", b"Int64"), (b"Float32", b"Float64"),
               (b"UInt32", b"UInt64"), (b"Int16", b"Int32")]
    cases = []
    for a, b in sources:
        if not all(re.search(rb"(?<![a-zA-Z0-9_])" + v + rb"(?![a-zA-Z0-9_])", doc)
                   for v in (a, b)):
            continue
        assert len(a) == len(b)
        for query in (b"Selected type: ", b"Selected type = "):
            for key in (b"alpha", b"omega"):
                tail = b"\nThe selection is fixed by the mapping above. Label: " + key + b".\n" + query
                left = b"Types:\nalpha = " + a + b"\nomega = " + b + b"\n"
                right = b"Types:\nalpha = " + b + b"\nomega = " + a + b"\n"
                prompts = (left + tail, right + tail)
                assert len(prompts[0]) == len(prompts[1]) and len(tail) >= 32
                assert prompts[0][-32:] == prompts[1][-32:] and prompts[0] != prompts[1]
                answers = (a, b) if key == b"alpha" else (b, a)
                cases.append((f"{a.decode()}/{b.decode()}:{key.decode()}:{query.decode()}",
                              answers, prompts))
    if len(cases) < 4:
        raise ValueError("no preregistered identifier pair in pinned Julia documentation")
    return cases


FRESH_SOURCES = {
    "julia_functions": ("doc/src/manual/functions.md", "0eaf6ebd8ac4d37a70580cce99d58e2eb3850a99"),
    "rust_vectors": ("src/ch08-01-vectors.md", "25b8f67bf76f9baf77712665f4b55e2543df291a"),
}


def fresh_panel(doc, training):
    """Predeclared offsets; skip exact 32-byte overlap without reading model scores."""
    for start in range(1024, len(doc) - 2048, 512):
        span = doc[start:start + 2049]
        if all(span[i:i + 32] not in section
               for section in training for i in range(len(span) - 31)):
            return span, (start, start + len(span))
    raise ValueError("no complete disjoint fresh panel")



CLASSES = ("Doc/tutorial/classes.rst", "492568961d8a513d25b03b0312606e825b3ba370")
CONTINUATIONS = (b"Complex", b"Dog", b"add_trick", b"Warehouse", b"Employee", b"reverse")


def genuine_cases(doc, training):
    cases = {}
    for line in re.finditer(rb"^ +>>> (.+)$", doc, re.MULTILINE):
        if line[1].startswith((b"class ", b"def ")):
            continue
        for match in re.finditer(rb"\b([A-Za-z_][A-Za-z_0-9]*)\(", line[1]):
            name = match[1]
            start = line.start(1) + match.start(1)
            if name not in CONTINUATIONS or name in cases or start < 256:
                continue
            prior = doc[start-256:start-32]
            declared = re.findall(rb"\b(?:class|def) ([A-Za-z_][A-Za-z_0-9]*)\b", prior)
            if name not in declared:
                continue
            prompt = doc[start-256:start]
            span = prompt + name
            if any(span[i:i+32] in chapter for chapter in training for i in range(len(span)-31)):
                continue
            alternatives = sorted({x for x in declared if x != name and len(x) == len(name)})
            cases[name] = (start, prompt, alternatives[0] if alternatives else None)
    if tuple(cases) != CONTINUATIONS:
        raise ValueError(f"frozen Classes case coverage differs: {tuple(cases)}")
    return cases


@torch.inference_mode()
def score_genuine(model, cases):
    model.eval()
    scores = []
    for name, (offset, full, alternative) in cases.items():
        record = {"target": name.decode(), "offset": offset,
                  "prefix_sha256": hashlib.sha256(full).hexdigest(),
                  "alternative": alternative.decode() if alternative else None}
        for label, prefix in (("full", full), ("local", full[-32:])):
            guess = prefix
            for _ in name:
                logits = model(torch.tensor(list(guess), dtype=torch.long)[None])[0, -1]
                if not torch.isfinite(logits).all():
                    raise ValueError("nonfinite greedy logits")
                guess += bytes([int(logits.argmax())])
            row = {"exact": guess[len(prefix):] == name}
            if alternative:
                def nll(value):
                    inp = torch.tensor(list(prefix + value[:-1]), dtype=torch.long)[None]
                    logits = model(inp)[0, -len(value):]
                    return float(F.cross_entropy(logits, torch.tensor(list(value)), reduction="sum"))
                row["candidate_margin_nats"] = nll(alternative) - nll(name)
            record[label] = row
        scores.append(record)
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for label in ("train", "dev", "holdout", "julia_arrays", "rust_enums", "modules", "errors"):
        p.add_argument(label, type=Path)
    p.add_argument("--seed", required=True, choices=SEEDS, type=int)
    p.add_argument("--matched-labels", action="store_true")
    p.add_argument("--prefix-probes", nargs=2, type=Path)
    p.add_argument("--fresh-docs", nargs=2, type=Path)
    p.add_argument("--equal-time", action="store_true")
    p.add_argument("--classes-continuations", type=Path)
    args = p.parse_args()
    if args.equal_time and not args.fresh_docs:
        p.error("--equal-time requires --fresh-docs")
    if args.fresh_docs and (not args.matched_labels or args.prefix_probes):
        p.error("--fresh-docs requires --matched-labels and excludes --prefix-probes")
    if args.prefix_probes and not args.matched_labels:
        p.error("--prefix-probes requires --matched-labels")
    train = pilot.pinned(args.train, pilot.TRAIN)
    training = {"train": train} | {
        name: pilot.pinned(getattr(args, name), identity)
        for name, identity in TRAIN_EXPANSION.items()
    }
    genuine = (genuine_cases(pilot.pinned(args.classes_continuations, CLASSES), training.values())
               if args.classes_continuations else {})
    probes = {
        name: prefix_windows(pilot.pinned(file, identity), training.values())
        for (name, identity), file in zip(PREFIX_SOURCES.items(), args.prefix_probes or ())
    }
    cases = (dependency_cases(pilot.pinned(args.prefix_probes[0], PREFIX_SOURCES["julia_types"]))
             if args.prefix_probes else [])
    panels = {
        name: pilot.pinned(getattr(args, name), identity)[slice(*SPANS[name])]
        for name, identity in (("dev", DEV), ("holdout", HOLDOUT),
                               ("julia_arrays", JULIA_ARRAYS),
                               ("rust_enums", RUST_ENUMS))
    }
    panel_offsets = SPANS
    if args.fresh_docs:
        frozen = {
            name: fresh_panel(pilot.pinned(file, identity), training.values())
            for (name, identity), file in zip(FRESH_SOURCES.items(), args.fresh_docs, strict=True)
        }
        panels = {name: value[0] for name, value in frozen.items()}
        panel_offsets = {name: value[1] for name, value in frozen.items()}
    context = 128
    overlap_guard = 32
    for name, data in panels.items():
        assert len(data) == panel_offsets[name][1] - panel_offsets[name][0]
        assert all(
            data[i:i+overlap_guard] not in document
            for document in training.values() for i in range(len(data)-overlap_guard+1)
        ), f"{name}: shared exact {overlap_guard}-byte substring with training"
    manifest, candidate = pilot.evaluator.trainer.load_model_candidate(pilot.evaluator.MANIFEST)
    assert candidate["family"] == "anc_omega"
    torch.set_num_threads(2)
    device = torch.device("cpu")

    def score(model):
        model.eval()
        return {str(window): {
            k: pilot.evaluator._score_bytes(model, v, window, device)["bits_per_byte"]
            for k, v in panels.items()
        } for window in ((32,) if args.fresh_docs else (32, 128))}

    results = []
    pairs = list(RATES.items())
    full_plan = CHAPTER_PLAN + CHAPTER_EXTENSION
    arms = (
        list(product(pairs, (32,) if args.fresh_docs else TRAIN_CONTEXTS))
        if args.matched_labels else [(pair, context) for pair in pairs]
    )
    if args.matched_labels and args.seed == 307:
        arms.reverse()
    offsets = STEPS * (2 if args.equal_time else 1)
    full_plan *= 2 if args.equal_time else 1
    budget = 24.0 if args.equal_time else UPDATE_BUDGET_SECONDS
    target_count = MATCHED_TARGETS if args.matched_labels else context
    target_ledger = []
    if args.matched_labels:
        for start, chapter in zip(offsets[:len(offsets) if args.equal_time else MATCHED_STEPS],
                                         full_plan[:len(offsets) if args.equal_time else MATCHED_STEPS], strict=True):
            labels = training[chapter][start + 1:start + target_count + 1]
            assert len(labels) == target_count and start >= max(TRAIN_CONTEXTS) - target_count
            target_ledger.append((chapter, start + 1, hashlib.sha256(labels).hexdigest()))
    initial_by_architecture = {}
    for (arm, lr), train_context in arms:
        assert len(full_plan) == len(offsets)
        torch.manual_seed(args.seed)
        if arm == "anc_omega":
            model = pilot.evaluator.trainer.build_training_model(
                candidate, activation_checkpoint_chunk_size=context,
            )
            expected = manifest["parameter_accounting"]["formula_trainable_parameters"]
            assert expected == 99_807_776
        else:
            path = pilot.evaluator.trainer.ROOT / (
                "experiments/architecture-search/agi-100m-matched-family-reference-v1.json"
            )
            catalog = json.loads(path.read_text(encoding="utf-8"))
            spec = next(c for c in catalog["candidates"] if c["candidate_id"] == "A100-TRF-001")
            model = TransformerFamilyModel(spec)
            expected = spec["expected"]["trainable_parameters"]
            assert expected == 100_024_704
        assert model.count_parameters() == expected
        opt = torch.optim.AdamW(model.parameters(), lr=lr, foreach=False)
        initial = score(model)
        assert initial_by_architecture.setdefault(arm, initial) == initial
        actual_ledger = []
        trajectory = []
        update_seconds = 0.0
        crossing = None
        for step, (start, chapter) in enumerate(zip(offsets, full_plan, strict=True), 1):
            source = training[chapter]
            model.train()
            input_start = start - (train_context - target_count)
            sequence = source[input_start:start + target_count + 1]
            assert input_start >= 0 and len(sequence) == train_context + 1
            if args.matched_labels:
                actual_ledger.append((
                    chapter, input_start + train_context - target_count + 1,
                    hashlib.sha256(sequence[-target_count:]).hexdigest(),
                ))
            ids = torch.tensor(list(sequence), dtype=torch.long).unsqueeze(0)
            targets = ids[:, -target_count:]
            opt.zero_grad(set_to_none=True)
            started = time.perf_counter()
            logits = model(ids[:, :-1])[:, -target_count:]
            assert logits.shape == (1, target_count, 256)
            loss = F.cross_entropy(logits.reshape(-1, 256), targets.reshape(-1))
            loss.backward()
            loss_value = float(loss.detach())
            norm = float(torch.nn.utils.get_total_norm(
                [p.grad for p in model.parameters()], error_if_nonfinite=True,
            ))
            assert math.isfinite(loss_value) and math.isfinite(norm)
            opt.step()
            elapsed = time.perf_counter() - started
            update_seconds += elapsed
            reached = (
                (args.equal_time or not args.matched_labels) and crossing is None and update_seconds >= budget
            )
            score_now = reached or step == 16 or (args.matched_labels and step == MATCHED_STEPS)
            trajectory.append({
                "step": step, "chapter": chapter, "training_nats": loss_value,
                "training_gradient_l2_unclipped": norm, "forward_to_update_seconds": elapsed,
                "cumulative_update_seconds": update_seconds, "bpb": score(model) if score_now else None,
            })
            if reached:
                crossing = trajectory[-1]
            timed_done = step >= 16 and crossing is not None
            if (args.equal_time and reached) or (not args.equal_time and (
                    (args.matched_labels and step == MATCHED_STEPS) or timed_done)):
                break
        if args.equal_time:
            assert crossing is not None and actual_ledger == target_ledger[:len(trajectory)]
        elif args.matched_labels:
            assert actual_ledger == target_ledger and len(trajectory) == MATCHED_STEPS
        else:
            assert crossing is not None, f"{arm}: cap not crossed in {len(trajectory)} updates"
        results.append({
            "arm": arm, "parameters": expected, "lr": lr, "initial_bpb": initial,
            "classes_continuations": score_genuine(model, genuine),
            "prefix_probe": score_prefix(model, probes),
            "dependency_probe": score_dependency(model, cases),
            "trajectory": trajectory, "time_crossing": crossing,
            "crossing_target_bytes": None if crossing is None else crossing["step"] * target_count,
            "train_context": train_context,
            "trained_target_bytes": len(trajectory) * target_count,
            "training_input_bytes": len(trajectory) * train_context,
            "target_ledger_sha256": (
                hashlib.sha256(json.dumps(actual_ledger).encode()).hexdigest()
                if args.matched_labels else None
            ),
        })
        del opt, model, logits, loss
        gc.collect()
    if args.equal_time:
        times = [a["time_crossing"]["cumulative_update_seconds"] for a in results]
        if max(times) > budget + 1.5 or max(times) - min(times) > 1.5:
            raise ValueError(f"unmatched CPU update-time crossings: {times}")
    print(json.dumps({
        "study_only": True, "seed": args.seed, "context": context,
        "source": pilot.SOURCE, "holdout_source": HOLDOUT_SOURCE, "rust_source": RUST_SOURCE, "train_offsets": STEPS,
        "matched_labels": args.matched_labels,
        "equal_time": args.equal_time,
        "update_budget_seconds": budget if args.equal_time or not args.matched_labels else None,
        "target_count_per_update": target_count,
        "target_ledger": target_ledger,
        "prefix_probe_contract": {
            "sources": PREFIX_SOURCES,
            "source_revisions": (HOLDOUT_SOURCE, RUST_SOURCE),
            "far_bytes": 96, "local_bytes": 32, "targets_per_window": 32,
            "windows": {name: [
                [offset, hashlib.sha256(span).hexdigest(), hashlib.sha256(span[-32:]).hexdigest(),
                 control_offset, hashlib.sha256(control).hexdigest()]
                for offset, span, control_offset, control in windows
            ] for name, windows in probes.items()},
        },
        "timing_scope": "CPU forward/backward/grad norm/AdamW only; no scoring or startup",
        "max_target_bytes_per_arm": target_count * (len(offsets) if args.equal_time else MATCHED_STEPS if args.matched_labels else len(STEPS)),
        "panel_offsets": panel_offsets,
        "fresh_sources": FRESH_SOURCES if args.fresh_docs else {},
        "train_chapter_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in training.items()},
        "train_expansion": TRAIN_EXPANSION,
        "panel_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in panels.items()},
        "scored_bytes_per_panel": {k: len(v) - 1 for k, v in panels.items()}, "arms": results,
        "chapters": {"train": pilot.TRAIN[0], "dev": DEV[0], "holdout": HOLDOUT[0],
                     "julia_arrays": JULIA_ARRAYS[0], "rust_enums": RUST_ENUMS[0]},
    }, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
