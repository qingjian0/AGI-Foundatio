from __future__ import annotations

from argparse import Namespace

import pytest

from scripts.run_unified_experiments import run_matrix


def test_matrix_requires_reference_model_in_comparison_set(tmp_path) -> None:
    args = Namespace(
        reference_model="candidate_a",
        models=["dense_m"],
        objectives=["B0"],
        seeds=[17],
        output_dir=tmp_path,
    )
    with pytest.raises(ValueError, match="reference_model"):
        run_matrix(args)


def test_matrix_rejects_empty_axes(tmp_path) -> None:
    args = Namespace(
        reference_model="candidate_a",
        models=["candidate_a"],
        objectives=[],
        seeds=[17],
        output_dir=tmp_path,
    )
    with pytest.raises(ValueError, match="non-empty"):
        run_matrix(args)
