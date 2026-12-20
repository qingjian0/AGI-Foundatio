from __future__ import annotations

import json
from pathlib import Path

import pytest

from agi_ai.ama_bench import (
    AMA_DATASET_REVISION,
    BM25Index,
    evaluate_retrieval,
    extract_turn_references,
    prepare_manifest,
    retrieve_event_indices,
)


def _episode() -> dict:
    return {
        "episode_id": 7,
        "task": "test trajectory",
        "task_type": "navigation",
        "domain": "Test",
        "success": True,
        "num_turns": 3,
        "total_tokens": 42,
        "trajectory": [
            {"turn_idx": 0, "action": "look", "observation": "red door is closed"},
            {"turn_idx": 1, "action": "push", "observation": "red door opens"},
            {"turn_idx": 2, "action": "move", "observation": "agent enters room"},
        ],
        "qa_pairs": [
            {
                "question_uuid": "q-1",
                "type": "A",
                "question": "At step 1, what action caused the red door to open, and what happened at step 2?",
                "answer": "The agent pushed the door, then entered the room.",
            },
            {
                "question_uuid": "q-2",
                "type": "B",
                "question": "What is the final observation?",
                "answer": "The agent enters room.",
            },
            {
                "question_uuid": "q-3",
                "type": "C",
                "question": "At steps 1 and 2, what happened?",
                "answer": "The door opened and the agent entered.",
            },
        ],
    }


def test_step_reference_parser_handles_ranges_and_conjunctions() -> None:
    assert extract_turn_references("At steps 2-4 and 7, then step 9.") == [2, 3, 4, 7, 9]


def test_prepare_manifest_preserves_test_split_and_builds_event_graph(tmp_path: Path) -> None:
    source = tmp_path / "ama.jsonl"
    source.write_text(json.dumps(_episode()) + "\n", encoding="utf-8")
    summary = prepare_manifest(source, tmp_path / "out")
    assert summary["dataset_revision"] == AMA_DATASET_REVISION
    assert summary["official_split"] == "test"
    assert summary["training_eligible"] is False
    assert summary["episode_count"] == 1
    assert summary["task_count"] == 3
    assert summary["qa_with_explicit_turn_references"] == 2
    episodes = [
        json.loads(line)
        for line in (tmp_path / "out/episodes.jsonl").read_text().splitlines()
    ]
    tasks = [
        json.loads(line)
        for line in (tmp_path / "out/tasks.jsonl").read_text().splitlines()
    ]
    assert len(episodes[0]["graph_edges"]) == 5
    assert tasks[0]["referenced_turn_indices"] == [1, 2]
    assert tasks[0]["evidence_supervision"] is True
    assert tasks[1]["evidence_supervision"] is False


def test_structured_action_and_observation_payloads_are_preserved() -> None:
    row = _episode()
    row["trajectory"][1]["action"] = {"tool": "click", "args": {"x": 1}}
    row["trajectory"][1]["observation"] = {"url": "https://example.test", "text": "red door opens"}
    parsed = __import__("agi_ai.ama_bench", fromlist=["_validate_episode"])._validate_episode(row, 1)
    event = parsed["trajectory"][1]
    assert event["action"] == {"tool": "click", "args": {"x": 1}}
    assert '"tool":"click"' in event["action_text"]
    assert event["observation"]["text"] == "red door opens"
    assert "red door opens" in event["observation_text"]


def test_bm25_retrieval_does_not_depend_on_gold_answer() -> None:
    events = _episode()["trajectory"]
    first = retrieve_event_indices(
        "What action caused the red door to open?", events,
        method="bm25", question_uuid="q-1",
    )
    task = _episode()["qa_pairs"][0]
    task["answer"] = "A secret string absent from every observation."
    second = retrieve_event_indices(
        task["question"], events, method="bm25", question_uuid="q-1",
    )
    assert first == second


def test_causal_window_contains_anchor_and_temporal_neighbors() -> None:
    events = _episode()["trajectory"]
    order = retrieve_event_indices(
        "What action caused the red door to open?", events,
        method="causal_window", question_uuid="q-1",
    )
    assert set(order[:3]) == {0, 1, 2}


def test_retrieval_metrics_only_use_explicit_aligned_references() -> None:
    episode = _episode()
    episodes = {7: {
        **episode,
        "trajectory": [
            {
                "event_id": f"7:{event['turn_idx']}",
                "turn_idx": event["turn_idx"],
                "action": event["action"],
                "observation": event["observation"],
            }
            for event in episode["trajectory"]
        ],
    }}
    tasks = [
        {
            "episode_id": 7,
            "question_uuid": qa["question_uuid"],
            "question": qa["question"],
            "answer": qa["answer"],
            "referenced_turn_indices": [1, 2] if qa["question_uuid"] != "q-2" else [],
            "missing_turn_references": [],
        }
        for qa in episode["qa_pairs"]
    ]
    report = evaluate_retrieval(episodes, tasks, top_k=(1, 3))
    assert report["eligible_explicit_reference_tasks"] == 2
    assert report["total_tasks"] == 3
    assert report["methods"]["oracle"]["at_k"]["3"]["recall"] == 1.0
    assert report["methods"]["oracle"]["at_k"]["3"]["complete_evidence_rate"] == 1.0


def test_prepare_rejects_duplicate_episode_ids(tmp_path: Path) -> None:
    source = tmp_path / "duplicate.jsonl"
    row = json.dumps(_episode())
    source.write_text(row + "\n" + row + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate episode_id"):
        prepare_manifest(source, tmp_path / "out")


def test_bm25_rejects_empty_documents() -> None:
    with pytest.raises(ValueError, match="at least one"):
        BM25Index([])


def test_step_reference_parser_excludes_oversized_ranges_without_aborting() -> None:
    assert extract_turn_references("Summarize steps 1-1000.") == []


def test_step_reference_parser_normalizes_reversed_ranges() -> None:
    assert extract_turn_references("Summarize steps 4-2.") == [2, 3, 4]


def test_structured_and_null_event_payloads_are_retrievable() -> None:
    events = [
        {"turn_idx": 0, "action": None, "observation": {"state": "door closed"}},
        {"turn_idx": 1, "action": {"verb": "push"}, "observation": None},
    ]
    order = retrieve_event_indices(
        "What happened to the door?", events, method="bm25", question_uuid="structured",
    )
    assert sorted(order) == [0, 1]
    episodes = {9: {"trajectory": events}}
    tasks = [{
        "episode_id": 9,
        "question_uuid": "structured",
        "question": "What happened to the door?",
        "referenced_turn_indices": [0],
        "missing_turn_references": [],
    }]
    report = evaluate_retrieval(episodes, tasks, top_k=(1, 2))
    assert report["eligible_explicit_reference_tasks"] == 1
