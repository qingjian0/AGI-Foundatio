from scripts.compare_tokenizers import evaluate_tokenizer, percentile


class FakeProcessor:
    def encode(self, text: str, out_type: type = int) -> list[int]:
        return [ord(char) % 5 for char in text]

    def id_to_piece(self, index: int) -> str:
        return "<0x41>" if index == 1 else f"piece-{index}"

    def unk_id(self) -> int:
        return 4


def test_tokenizer_metrics_are_consistent_and_handle_empty_documents() -> None:
    result = evaluate_tokenizer(FakeProcessor(), ["abc", "de", ""])
    assert result["documents"] == 3
    assert result["characters"] == 5
    assert result["tokens"] == 5
    assert result["byte_fallback_tokens"] == 1
    assert result["unknown_tokens"] == 1
    assert result["sequence_length"] == {"p50": 2, "p90": 3, "p95": 3, "max": 3}


def test_percentile_uses_nearest_rank_and_empty_fallback() -> None:
    assert percentile([1, 2, 3, 4], 0.50) == 2
    assert percentile([], 0.95) == 0
