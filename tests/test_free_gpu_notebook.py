"""Regression checks for the documented free-GPU notebook."""

import json
from pathlib import Path


def test_free_gpu_notebook_runs_all_primary_smoke_models() -> None:
    path = Path(__file__).parents[1] / "notebooks" / "free_hf_backbone_smoke_kaggle.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    source = "\n".join(
        line
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
        for line in cell["source"]
    )
    assert "--model pythia" in source
    assert "--model smollm2-135m" in source
    assert "--model gpt-x3" in source
    assert "--model smollm2-135m-intermediate --revision" in source
    assert "cd6db122f2fe64994a4f97cfd63428aeb07701ca" in source
    assert "compare_hf_backbone_reports.py" in source
    assert "93efa2f097d58c2a74874c7e644dbc9b0cee75a2" in source
    assert "50f5173d932e8e61f858120bcb800b97af589f46" in source


def test_free_gpu_notebook_includes_reproducible_cognitive_short_run() -> None:
    path = Path(__file__).parents[1] / "notebooks" / "free_hf_backbone_smoke_kaggle.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    source = "\n".join(
        line
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
        for line in cell["source"]
    )
    assert "--examples-per-task 8" in source
    assert "--seed 17" in source
    assert "--seed 29" in source
    assert "--seed 43" in source
