"""Static V2 authored holdout audit (no model training or scoring)."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import unicodedata

from run_native_cpython_pilot import (
    ARCHIVE_SHA256, DIAGNOSTIC_DOCUMENTS, REV, REVERSIBLE_TRAINER_REV, prepare, run, sha,
)
import subprocess


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def ngrams(s, n=32):
    return {s[i:i+n] for i in range(max(0, len(s)-n+1))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("repo", "archive", "fixture", "report"):
        p.add_argument("--" + option, required=True, type=Path)
    p.add_argument("--fit-extra", type=Path, help="Extra authored training JSON; never read from a holdout")
    args = p.parse_args()
    repo, archive = args.repo.resolve(), args.archive.resolve()
    rev = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], text=True)
    if rev != REVERSIBLE_TRAINER_REV or dirty or sha(archive) != ARCHIVE_SHA256:
        raise ValueError("Unpinned input")
    sys.path.insert(0, str(repo / "src"))
    import sentencepiece as spm
    from agi_ai.reversible_codec import escape, unescape

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        split_manifest = prepare(archive, out)
        extras = []
        if args.fit_extra:
            extras = json.loads(args.fit_extra.read_text(encoding="utf-8"))
            if not isinstance(extras, list) or any(not isinstance(d, str) or not d.strip() for d in extras):
                raise ValueError("Expected nonempty authored training documents")
            if not extras or len({norm(d) for d in extras}) != len(extras):
                raise ValueError("Empty or duplicate training additions")
            with (out / "train.jsonl").open("a", encoding="utf-8") as f:
                for i, body in enumerate(extras):
                    f.write(json.dumps({"text": body, "split": "train",
                                        "record_id": f"fit-extra-{i}"}, ensure_ascii=False) + "\n")
        bundle = out / "reversible"
        run(repo, "experiment_reversible_sentencepiece.py", "--data", out,
            "--export-candidate", bundle, log=out / "tokenizer.log")
        model = bundle / "tokenizer.model"
        processor = spm.SentencePieceProcessor(model_file=str(model))
        if processor.get_piece_size() != 16384:
            raise ValueError("Unexpected tokenizer vocabulary")
        exact, grams = set(), set()
        per_split = {}
        sources = {}
        for split in ("train", "validation", "test"):
            sources[split] = [norm(json.loads(line)["text"]) for line in
                              (out / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
        sources["v1"] = [norm(d) for docs in DIAGNOSTIC_DOCUMENTS.values() for d in docs]
        for split, docs in sources.items():
            exact.update(docs)
            here = set().union(*(ngrams(d) for d in docs))
            per_split[split] = {"documents": len(docs), "unique_32grams": len(here)}
            grams.update(here)

        fixture = json.loads(args.fixture.read_text(encoding="utf-8"))
        if fixture["schema"] != "authored-v2/1" or len(fixture["docs"]) != 36:
            raise ValueError("Unexpected V2 fixture")
        groups, seen_ids, seen = defaultdict(Counter), set(), set()
        summaries, manifest = defaultdict(Counter), []
        for row in fixture["docs"]:
            i, group, cat, body = (row[k] for k in ("id", "group", "category", "body"))
            normalized = norm(body)
            # Exact normalized whole-document containment, plus any exact shared 32-char window.
            # Rules cannot establish semantic/translation independence.
            overlap = ngrams(normalized) & grams
            if (i in seen_ids or not normalized or normalized in exact or normalized in seen
                    or any(normalized in d for docs in sources.values() for d in docs) or overlap):
                raise ValueError(f"Leakage candidate or duplicate: {i} ({len(overlap)} shared windows)")
            seen_ids.add(i)
            seen.add(normalized)
            groups[group][cat] += 1
            ids = processor.encode(escape(body), out_type=int)
            if not ids or len(ids) > 128 or unescape(processor.decode(ids)) != body:
                raise ValueError(f"Lossy or truncated example: {i}")
            fallback = sum(bool(re.fullmatch(r"<0x[0-9A-F]{2}>", processor.id_to_piece(t))) for t in ids)
            raw = body.encode("utf-8")
            counts = dict(documents=1, utf8_bytes=len(raw), codepoints=len(body),
                          pieces=len(ids), byte_fallback_pieces=fallback)
            summaries[cat].update(counts)
            manifest.append({"id": i, "group": group, "category": cat, **counts,
                             "sha256": hashlib.sha256(raw).hexdigest()})
        if len(groups) != 6 or any(c != {"zh": 2, "en": 2, "code": 2} for c in groups.values()):
            raise ValueError("Unbalanced topic groups")
        stats = {
            c: {**v, "pieces_per_utf8_byte": v["pieces"] / v["utf8_bytes"],
                "pieces_per_codepoint": v["pieces"] / v["codepoints"],
                "byte_fallback_piece_share": v["byte_fallback_pieces"] / v["pieces"]}
            for c, v in summaries.items()
        }
        report = {"kind": "static-authored-holdout-gate-not-model-eval", "fixture_sha256": sha(args.fixture),
                  "tokenizer_sha256": sha(model), "tokenizer_profile_sha256": sha(bundle / "profile.json"),
                  "trainer_sha": rev, "source_sha": REV, "source_archive_sha256": sha(archive),
                  "split_manifest": split_manifest, "checks": per_split,
                  "fit_extra": [{"bytes": len(d.encode("utf-8")),
                                 "sha256": hashlib.sha256(d.encode("utf-8")).hexdigest()} for d in extras],
                  "fit_extra_file_sha256": sha(args.fit_extra) if args.fit_extra else None, "topic_groups": sorted(groups),
                  "limits": "NFKC/casefold/whitespace exact containment and shared 32-character windows only, no fuzzy paraphrase or translation detection; no checkpoints scored",
                  "stats": stats, "documents": manifest}
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
