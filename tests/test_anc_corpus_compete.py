import pytest

from scripts.anc_corpus_compete import summarize_results


def test_competition_summary_uses_explicit_byte_count():
    rows = [
        {
            "architecture": "scalable",
            "backend": "autograd",
            "memory_backend": "chunked",
            "seed": 17,
            "validation_final_bits_per_byte": 3.25,
            "training_bytes_per_second": 1000.0,
            "parameters": 12345,
            "corpus_sha256": "train-hash",
            "eval_sha256": "eval-hash",
            "training_bytes": 16384,
            "training_tokens": 999,
        },
        {
            "architecture": "scalable",
            "backend": "autograd",
            "memory_backend": "chunked",
            "seed": 29,
            "validation_final_bits_per_byte": 3.5,
            "training_bytes_per_second": 1200.0,
            "parameters": 12345,
            "corpus_sha256": "train-hash",
            "eval_sha256": "eval-hash",
            "training_bytes": 16384,
            "training_tokens": 999,
        },
    ]
    summary = summarize_results(rows)["scalable/autograd/chunked"]
    assert summary["training_bytes_per_seed"] == 16384
    assert summary["seeds"] == [17, 29]
    assert summary["median_bpb"] == 3.375
    assert summary["median_bytes_per_second"] == 1100.0
