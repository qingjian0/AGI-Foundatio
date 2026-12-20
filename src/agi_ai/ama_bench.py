"""Pinned AMA-Bench ingestion and event-retrieval evaluation primitives."""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

AMA_DATASET_ID = "AMA-bench/AMA-bench"
AMA_DATASET_REVISION = "a5777378066f53229a94557a7b192435cd027909"
AMA_DATASET_FILE = "test/open_end_qa_set.jsonl"
AMA_DATASET_LICENSE = "mit"
AMA_SCHEMA = "anc-ama-bench-manifest-v1"
TOKEN_PATTERN = re.compile(r"[^\W_]+(?:[_'-][^\W_]+)*", re.UNICODE)
STEP_PATTERN = re.compile(
    r"\b(?:steps?|turns?)\s+(\d+)(?:\s*(?:-|–|—|to)\s*(\d+))?",
    re.IGNORECASE,
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_json_line(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _event_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def extract_turn_references(question: str, *, max_references: int = 64) -> list[int]:
    """Extract explicit step/turn references, including compact 'steps 4 and 5' forms."""
    if not isinstance(question, str):
        raise TypeError("question must be text")
    references: set[int] = set()
    for match in STEP_PATTERN.finditer(question):
        start = int(match.group(1))
        end = int(match.group(2)) if match.group(2) else start
        if end < start:
            start, end = end, start
        if end - start > max_references:
            # A very wide range is not a usable evidence label. Exclude the
            # whole question from reference supervision instead of aborting
            # ingestion or silently scoring a partial range.
            return []
        references.update(range(start, end + 1))
        tail = question[match.end():]
        connector = re.match(r"(?:\s*(?:,|and)\s*(\d+))+", tail, re.IGNORECASE)
        if connector:
            references.update(int(value) for value in re.findall(r"\d+", connector.group(0)))
        if len(references) > max_references:
            raise ValueError("too many explicit step references")
    return sorted(references)


def _validate_episode(record: object, line_number: int) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise TypeError(f"line {line_number}: episode must be an object")
    episode_id = record.get("episode_id")
    trajectory = record.get("trajectory")
    qa_pairs = record.get("qa_pairs")
    if type(episode_id) is not int or episode_id < 0:
        raise TypeError(f"line {line_number}: invalid episode_id")
    if not isinstance(trajectory, list) or not trajectory:
        raise TypeError(f"line {line_number}: trajectory must be a non-empty list")
    if not isinstance(qa_pairs, list) or not qa_pairs:
        raise TypeError(f"line {line_number}: qa_pairs must be a non-empty list")

    events: list[dict[str, Any]] = []
    previous_turn = -1
    previous_observation_hash: dict[str, int] = {}
    edges: list[dict[str, Any]] = []
    for index, raw_event in enumerate(trajectory):
        if not isinstance(raw_event, dict):
            raise TypeError(f"line {line_number}: trajectory event must be an object")
        turn_idx = raw_event.get("turn_idx")
        action = raw_event.get("action")
        observation = raw_event.get("observation")
        if type(turn_idx) is not int:
            raise TypeError(f"line {line_number}: turn_idx must be an integer")
        if turn_idx <= previous_turn:
            raise ValueError(f"line {line_number}: turn_idx must be strictly increasing")
        action_text = _event_text(action)
        observation_text = _event_text(observation)
        observation_hash = hashlib.sha256(observation_text.encode("utf-8")).hexdigest()
        event_id = f"{episode_id}:{turn_idx}"
        event = {
            "event_id": event_id,
            "turn_idx": turn_idx,
            "action": action,
            "observation": observation,
            "action_text": action_text,
            "observation_text": observation_text,
            "observation_sha256": observation_hash,
            "repeated_observation_of": previous_observation_hash.get(observation_hash),
        }
        if index:
            edges.append({
                "source": f"{episode_id}:{previous_turn}",
                "target": event_id,
                "type": "temporal_precedence",
            })
        edges.append({
            "source": f"{event_id}:action",
            "target": f"{event_id}:observation",
            "type": "within_turn_action_observation",
        })
        if event["repeated_observation_of"] is not None:
            edges.append({
                "source": event_id,
                "target": f"{episode_id}:{event['repeated_observation_of']}",
                "type": "same_observation_state",
            })
        previous_observation_hash.setdefault(observation_hash, turn_idx)
        events.append(event)
        previous_turn = turn_idx

    valid_turns = {event["turn_idx"] for event in events}
    tasks: list[dict[str, Any]] = []
    for qa_index, raw_qa in enumerate(qa_pairs):
        if not isinstance(raw_qa, dict):
            raise TypeError(f"line {line_number}: QA pair must be an object")
        question = raw_qa.get("question")
        answer = raw_qa.get("answer")
        qa_type = raw_qa.get("type")
        question_uuid = raw_qa.get("question_uuid")
        if not all(isinstance(value, str) and value for value in (
            question, answer, qa_type, question_uuid,
        )):
            raise TypeError(f"line {line_number}: malformed QA pair {qa_index}")
        references = extract_turn_references(question)
        missing = [turn for turn in references if turn not in valid_turns]
        tasks.append({
            "task_id": f"{episode_id}:{question_uuid}",
            "episode_id": episode_id,
            "qa_index": qa_index,
            "qa_type": qa_type,
            "question_uuid": question_uuid,
            "question": question,
            "answer": answer,
            "referenced_turn_indices": references,
            "missing_turn_references": missing,
            "evidence_supervision": bool(references) and not missing,
        })

    return {
        "episode_id": episode_id,
        "task": str(record.get("task", "")),
        "task_type": str(record.get("task_type", "")),
        "domain": str(record.get("domain", "")),
        "success": bool(record.get("success", False)),
        "num_turns": len(events),
        "total_tokens": record.get("total_tokens"),
        "trajectory": events,
        "graph_edges": edges,
        "qa_count": len(tasks),
        "_tasks": tasks,
    }


def prepare_manifest(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    max_episodes: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Convert the official AMA-Bench JSONL into separate episode and QA manifests."""
    source = Path(input_path)
    destination = Path(output_dir)
    if max_episodes is not None and max_episodes < 1:
        raise ValueError("max_episodes must be positive")
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    if not source.is_file():
        raise FileNotFoundError(source)

    episodes: list[dict[str, Any]] = []
    tasks: list[dict[str, Any]] = []
    seen_episode_ids: set[int] = set()
    with source.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_number}: invalid JSONL") from exc
            episode = _validate_episode(raw, line_number)
            if episode["episode_id"] in seen_episode_ids:
                raise ValueError(f"line {line_number}: duplicate episode_id")
            seen_episode_ids.add(episode["episode_id"])
            tasks.extend(episode.pop("_tasks"))
            episodes.append(episode)

    if not episodes:
        raise ValueError("dataset contains no episodes")
    if max_episodes is not None and len(episodes) > max_episodes:
        episodes.sort(key=lambda item: hashlib.sha256(
            f"{seed}:{item['episode_id']}".encode("ascii")
        ).digest())
        selected_ids = {item["episode_id"] for item in episodes[:max_episodes]}
        episodes = [item for item in episodes if item["episode_id"] in selected_ids]
        tasks = [item for item in tasks if item["episode_id"] in selected_ids]

    destination.mkdir(parents=True, exist_ok=True)
    episodes_path = destination / "episodes.jsonl"
    tasks_path = destination / "tasks.jsonl"
    with episodes_path.open("w", encoding="utf-8", newline="\n") as stream:
        for episode in sorted(episodes, key=lambda item: item["episode_id"]):
            stream.write(stable_json_line(episode) + "\n")
    with tasks_path.open("w", encoding="utf-8", newline="\n") as stream:
        for task in sorted(tasks, key=lambda item: item["task_id"]):
            stream.write(stable_json_line(task) + "\n")

    domain_counts = Counter(item["domain"] for item in episodes)
    task_type_counts = Counter(item["task_type"] for item in episodes)
    qa_type_counts = Counter(item["qa_type"] for item in tasks)
    explicit_refs = sum(
        bool(item["referenced_turn_indices"]) and not item["missing_turn_references"]
        for item in tasks
    )
    missing_refs = sum(bool(item["missing_turn_references"]) for item in tasks)
    no_refs = sum(not item["referenced_turn_indices"] for item in tasks)
    summary = {
        "schema_version": AMA_SCHEMA,
        "dataset_id": AMA_DATASET_ID,
        "dataset_revision": AMA_DATASET_REVISION,
        "dataset_file": AMA_DATASET_FILE,
        "dataset_license": AMA_DATASET_LICENSE,
        "official_split": "test",
        "training_eligible": False,
        "source_sha256": sha256_file(source),
        "episodes_sha256": sha256_file(episodes_path),
        "tasks_sha256": sha256_file(tasks_path),
        "episode_count": len(episodes),
        "task_count": len(tasks),
        "event_count": sum(len(item["trajectory"]) for item in episodes),
        "qa_type_counts": dict(sorted(qa_type_counts.items())),
        "domain_counts": dict(sorted(domain_counts.items())),
        "task_type_counts": dict(sorted(task_type_counts.items())),
        "qa_with_explicit_turn_references": explicit_refs,
        "qa_with_missing_turn_references": missing_refs,
        "qa_without_turn_references": no_refs,
        "selection": {"max_episodes": max_episodes, "seed": seed},
        "annotation_note": (
            "Turn references are extracted from expert questions; they are weak, "
            "non-exhaustive evidence annotations, not gold answer spans."
        ),
    }
    (destination / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def tokenize(text: str) -> list[str]:
    return [token.casefold() for token in TOKEN_PATTERN.findall(text)]


class BM25Index:
    """Small deterministic BM25 implementation for event-level evidence ranking."""

    def __init__(self, documents: list[str], *, k1: float = 1.5, b: float = 0.75):
        if not documents:
            raise ValueError("BM25 requires at least one document")
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("invalid BM25 parameters")
        self.k1 = k1
        self.b = b
        self.tokens = [tokenize(document) for document in documents]
        self.lengths = [len(tokens) for tokens in self.tokens]
        self.average_length = sum(self.lengths) / len(self.lengths) or 1.0
        self.term_frequencies = [Counter(tokens) for tokens in self.tokens]
        document_frequency: Counter[str] = Counter()
        for counts in self.term_frequencies:
            document_frequency.update(counts.keys())
        self.idf = {
            term: math.log(1.0 + (len(documents) - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def score(self, query: str) -> list[float]:
        query_terms = tokenize(query)
        scores: list[float] = []
        for length, frequencies in zip(self.lengths, self.term_frequencies):
            norm = self.k1 * (1.0 - self.b + self.b * length / self.average_length)
            score = 0.0
            for term in query_terms:
                frequency = frequencies.get(term, 0)
                if frequency:
                    score += self.idf.get(term, 0.0) * (
                        frequency * (self.k1 + 1.0) / (frequency + norm)
                    )
            scores.append(score)
        return scores


def retrieve_event_indices(
    question: str,
    events: list[dict[str, Any]],
    *,
    method: str,
    question_uuid: str,
) -> list[int]:
    """Rank events without reading the answer or evidence-reference labels."""
    if method not in {"bm25", "causal_window", "recency", "random", "oracle"}:
        raise ValueError(f"unsupported retrieval method: {method}")
    if not events:
        return []
    if method == "oracle":
        return []
    if method == "recency":
        return sorted(range(len(events)), key=lambda pos: events[pos]["turn_idx"], reverse=True)
    if method == "random":
        import random
        seed = int.from_bytes(hashlib.sha256(question_uuid.encode("utf-8")).digest()[:8], "big")
        order = list(range(len(events)))
        random.Random(seed).shuffle(order)
        return order

    documents = [
        event.get("action_text", _event_text(event.get("action", ""))) + " "
        + event.get("observation_text", _event_text(event.get("observation", "")))
        for event in events
    ]
    scores = BM25Index(documents).score(question)
    ranked = sorted(range(len(events)), key=lambda pos: (-scores[pos], events[pos]["turn_idx"]))
    if method == "bm25":
        return ranked

    anchor = ranked[0]
    neighborhood = [anchor]
    if anchor > 0:
        neighborhood.append(anchor - 1)
    if anchor + 1 < len(events):
        neighborhood.append(anchor + 1)
    selected = set(neighborhood)
    return neighborhood + [position for position in ranked if position not in selected]


def evaluate_retrieval(
    episodes: dict[int, dict[str, Any]],
    tasks: Iterable[dict[str, Any]],
    *,
    top_k: tuple[int, ...] = (1, 5, 10),
) -> dict[str, Any]:
    """Score event retrieval only on QA with fully aligned explicit turn references."""
    if not top_k or any(k < 1 for k in top_k):
        raise ValueError("top_k values must be positive")
    task_rows = list(tasks)
    methods = ("bm25", "causal_window", "recency", "random", "oracle")
    eligible: list[dict[str, Any]] = []
    missing_episode = 0
    for task in task_rows:
        episode = episodes.get(task["episode_id"])
        if episode is None:
            missing_episode += 1
            continue
        if task["missing_turn_references"]:
            continue
        references = task["referenced_turn_indices"]
        valid_turns = {event["turn_idx"] for event in episode["trajectory"]}
        if references and all(turn in valid_turns for turn in references):
            eligible.append(task)

    # Cache one BM25 corpus index per episode and rank each task/method once.
    # The previous nested method × K loop rebuilt the same index repeatedly,
    # making a full held-out run needlessly expensive.
    index_cache: dict[int, BM25Index] = {}
    ranked_by_method: dict[str, list[tuple[list[int], set[int]]]] = {
        method: [] for method in methods
    }
    for task in eligible:
        episode_id = task["episode_id"]
        events = episodes[episode_id]["trajectory"]
        index = index_cache.get(episode_id)
        if index is None:
            documents = [
                event.get("action_text", _event_text(event.get("action", ""))) + " "
                + event.get("observation_text", _event_text(event.get("observation", "")))
                for event in events
            ]
            index = BM25Index(documents)
            index_cache[episode_id] = index

        scores = index.score(task["question"])
        bm25_positions = sorted(
            range(len(events)),
            key=lambda pos: (-scores[pos], events[pos]["turn_idx"]),
        )
        anchor = bm25_positions[0]
        causal_positions = [anchor]
        if anchor > 0:
            causal_positions.append(anchor - 1)
        if anchor + 1 < len(events):
            causal_positions.append(anchor + 1)
        causal_selected = set(causal_positions)
        causal_positions.extend(
            position for position in bm25_positions if position not in causal_selected
        )

        recency_positions = sorted(
            range(len(events)),
            key=lambda pos: events[pos]["turn_idx"],
            reverse=True,
        )
        import random
        seed = int.from_bytes(
            hashlib.sha256(task["question_uuid"].encode("utf-8")).digest()[:8],
            "big",
        )
        random_positions = list(range(len(events)))
        random.Random(seed).shuffle(random_positions)

        references = task["referenced_turn_indices"]
        oracle_turns = list(references) + [
            event["turn_idx"] for event in events
            if event["turn_idx"] not in set(references)
        ]
        turn_orders = {
            "bm25": [events[pos]["turn_idx"] for pos in bm25_positions],
            "causal_window": [events[pos]["turn_idx"] for pos in causal_positions],
            "recency": [events[pos]["turn_idx"] for pos in recency_positions],
            "random": [events[pos]["turn_idx"] for pos in random_positions],
            "oracle": oracle_turns,
        }
        gold = set(references)
        for method in methods:
            ranked_by_method[method].append((turn_orders[method], gold))

    results: dict[str, Any] = {}
    for method in methods:
        per_k: dict[str, Any] = {}
        reciprocal_ranks: list[float] = []
        for k in top_k:
            recall_values: list[float] = []
            complete_values: list[float] = []
            for ranked_turns, gold in ranked_by_method[method]:
                selected = set(ranked_turns[:k])
                recall_values.append(len(gold & selected) / len(gold))
                complete_values.append(float(gold <= selected))
                if k == max(top_k):
                    first_rank = next(
                        (rank for rank, turn in enumerate(ranked_turns, start=1) if turn in gold),
                        None,
                    )
                    reciprocal_ranks.append(0.0 if first_rank is None else 1.0 / first_rank)
            per_k[str(k)] = {
                "recall": sum(recall_values) / len(recall_values) if recall_values else None,
                "complete_evidence_rate": (
                    sum(complete_values) / len(complete_values) if complete_values else None
                ),
            }
        results[method] = {
            "at_k": per_k,
            "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else None,
        }

    return {
        "eligible_explicit_reference_tasks": len(eligible),
        "total_tasks": len(task_rows),
        "coverage": len(eligible) / len(task_rows) if task_rows else 0.0,
        "tasks_with_missing_episode": missing_episode,
        "top_k": list(top_k),
        "methods": results,
        "metric_scope": (
            "Event retrieval against explicit step references in expert questions only. "
            "This does not measure answer accuracy, full benchmark accuracy, or exhaustive "
            "evidence recall."
        ),
    }
