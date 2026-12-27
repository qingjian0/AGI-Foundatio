"""Tests for bounded corpus acquisition metadata."""

from scripts.collect_hf_corpus import build_record, shuffle_source_stream


def test_collector_preserves_declared_license_without_approving_source() -> None:
    record = build_record(
        {"id": "doc-1", "url": "https://example.org/doc", "title": "Example"},
        "Document body",
        dataset="example/dataset",
        revision="abc123",
        config=None,
        split="train",
        language_filter="all",
        language_field=None,
        source_language="en",
        declared_license="ODC-BY",
        collected_at="2026-12-10T00:00:00+00:00",
    )

    assert record["source"]["declared_license"] == "ODC-BY"
    assert record["source"]["license_review_status"] == "pending"
    assert record["text"] == "Document body"
    assert record["source_record_id"] == "doc-1"
    assert record["source_language"] == "en"
    assert record["source_languages"] == ["en"]
    assert record["text_characters"] == len("Document body")
    assert record["text_bytes"] == len(b"Document body")
    assert record["content_sha256"] == __import__("hashlib").sha256(
        b"Document body"
    ).hexdigest()


def test_collector_normalizes_multilingual_language_lists() -> None:
    record = build_record(
        {"id": "doc-multi", "lang": ["eng_Latn", "swh_Latn", "yor_Latn"]},
        "Multilingual sample",
        dataset="example/multilingual",
        revision="def456",
        config="hplt",
        split="train",
        language_filter="all",
        language_field="lang",
        source_language="und",
        declared_license="ODC-BY",
        collected_at="2026-12-11T00:00:00+00:00",
    )

    assert record["source_language"] == "mul"
    assert record["source_languages"] == ["eng_Latn", "swh_Latn", "yor_Latn"]


def test_collector_accepts_iso639_3_and_preserves_fineweb2_metadata() -> None:
    from scripts.collect_hf_corpus import build_record, language_matches

    assert language_matches("cmn", "zh")
    assert language_matches("zho", "zh")
    assert language_matches("cmn_Hani", "zh")
    assert language_matches("eng", "en")
    assert language_matches("eng_Latn", "en")
    assert language_matches(["eng_Latn", "cmn_Hani"], "zh")
    assert not language_matches("yue", "zh")

    record = build_record(
        {
            "id": "<urn:uuid:doc-1>",
            "url": "https://example.org/doc",
            "language": "cmn",
            "language_score": 0.97,
            "language_script": "Hani",
            "minhash_cluster_size": 12,
            "dump": "CC-MAIN-2026-12",
            "source": "Tele",
        },
        "中文文档",
        dataset="HuggingFaceFW/fineweb-2",
        revision="pinned",
        config="cmn_Hani",
        split="train",
        language_filter="zh",
        language_field="language",
        source_language="zh",
        collected_at="2026-12-13T00:00:00+00:00",
        declared_license="ODC-BY",
        primary_category="zh-general",
    )
    assert record["document_id"] == "<urn:uuid:doc-1>"
    assert record["source_language"] == "cmn"
    assert record["source_record_metadata"]["language_score"] == 0.97
    assert record["source_record_metadata"]["minhash_cluster_size"] == 12
    assert record["source_record_metadata"]["source"] == "Tele"
    assert record["source"]["license_review_status"] == "pending"


def test_collector_source_specific_filters_fail_closed_on_missing_values() -> None:
    from scripts.collect_hf_corpus import row_filter_reason

    assert row_filter_reason(
        {"language": "cmn", "language_score": 0.97},
        language="zh",
        language_field="language",
        min_language_score=0.9,
    ) is None
    assert row_filter_reason(
        {"language": "cmn", "language_score": 0.7},
        language="zh",
        language_field="language",
        min_language_score=0.9,
    ) == "min_language_score"
    assert row_filter_reason(
        {"quality_score": 0.95, "toxicity": {"score": 0.02}},
        min_quality_score=0.9,
        max_toxicity_score=0.01,
    ) == "max_toxicity_score"
    assert row_filter_reason({"score": 3}, min_score=4) == "min_score"
    assert row_filter_reason({}, min_quality_score=0.9) == "min_quality_score"


def test_collector_uses_paper_id_and_preserves_paper_metadata() -> None:
    from scripts.collect_hf_corpus import build_record

    record = build_record(
        {
            "paper_id": "paper-123",
            "title": "Paper title",
            "authors": "Author A; Author B",
            "year": "2024",
            "doi": "10.1234/example",
            "text_length": 12345,
        },
        "Paper full text",
        dataset="scientifi-papers/scientific-papers",
        revision="pinned",
        config="papers-3",
        split="train",
        language_filter="all",
        language_field=None,
        source_language="en",
        collected_at="2026-12-13T00:00:00+00:00",
        declared_license="CC-BY-4.0",
        primary_category="science-tech",
    )
    assert record["document_id"] == "paper-123"
    assert record["source_record_metadata"]["doi"] == "10.1234/example"
    assert record["source_record_metadata"]["authors"] == "Author A; Author B"
    assert record["source_record_metadata"]["text_length"] == 12345



def test_column_projection_excludes_large_embeddings_and_preserves_quality_metadata() -> None:
    from scripts.collect_hf_corpus import load_source_stream, validate_column_projection

    columns = [
        "text",
        "id",
        "date",
        "dump",
        "file_path",
        "language",
        "language_score",
        "language_script",
        "minhash_cluster_size",
        "top_langs",
        "url",
        "quality_score",
    ]
    validate_column_projection(
        columns,
        text_fields=["text"],
        language="zh",
        language_field="language",
        min_language_score=0.9,
        min_quality_score=0.01,
        min_score=None,
        max_toxicity_score=None,
    )

    calls = []

    def fake_load_dataset(dataset, **kwargs):
        calls.append((dataset, kwargs))
        return "stream"

    stream = load_source_stream(
        fake_load_dataset,
        dataset="epfml/FineWeb2-HQ",
        config="cmn_Hani",
        data_files=None,
        split="train",
        revision="pinned-hf-commit",
        columns=columns,
    )

    assert stream == "stream"
    assert calls[0][0] == "epfml/FineWeb2-HQ"
    assert calls[0][1]["columns"] == columns
    assert "embeddings" not in calls[0][1]["columns"]
    assert calls[0][1]["streaming"] is True


def test_column_projection_rejects_missing_text_and_filter_fields() -> None:
    import pytest

    from scripts.collect_hf_corpus import validate_column_projection

    with pytest.raises(ValueError, match="text"):
        validate_column_projection(
            ["id", "quality_score"],
            text_fields=["text"],
            language="all",
            language_field=None,
            min_language_score=None,
            min_quality_score=None,
            min_score=None,
            max_toxicity_score=None,
        )

    with pytest.raises(ValueError, match="quality_score"):
        validate_column_projection(
            ["text", "id"],
            text_fields=["text"],
            language="all",
            language_field=None,
            min_language_score=None,
            min_quality_score=0.9,
            min_score=None,
            max_toxicity_score=None,
        )

    with pytest.raises(ValueError, match="duplicate"):
        validate_column_projection(
            ["text", "text"],
            text_fields=["text"],
            language="all",
            language_field=None,
            min_language_score=None,
            min_quality_score=None,
            min_score=None,
            max_toxicity_score=None,
        )



def test_stream_shuffle_uses_explicit_memory_bounded_buffer() -> None:
    class FakeStream:
        def __init__(self):
            self.call = None

        def shuffle(self, *, seed: int, buffer_size: int):
            self.call = (seed, buffer_size)
            return self

    stream = FakeStream()
    result = shuffle_source_stream(stream, seed=20261213, buffer_size=256)

    assert result is stream
    assert stream.call == (20261213, 256)


def test_stream_shuffle_rejects_non_positive_buffer() -> None:
    import pytest

    with pytest.raises(ValueError, match="positive"):
        shuffle_source_stream([], seed=17, buffer_size=0)
