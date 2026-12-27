import math
import subprocess
import sys
from pathlib import Path

import torch

from agi_ai.anc_scalable import ScalableANC
from agi_ai.anc_tbptt import document_chunks, train_document, evaluate_document

def test_streaming_contract():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    tokens = torch.randint(0, 256, (2, 35))
    chunks = list(document_chunks(tokens, 8))
    assert torch.equal(torch.cat([c[:, 1:] for c in chunks], 1), tokens[:, 1:])
    for memory in (0, 4):
        model = ScalableANC(width=16, layers=2, group_dim=4, memory_dim=memory)
        full = evaluate_document(model, tokens, 34)
        split = evaluate_document(model, tokens, 8)
        assert full["tokens"] == split["tokens"] == 68
        assert abs(full["nats"] - split["nats"]) < 1e-5
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        before = model.embed.weight.detach().clone()
        result = train_document(model, opt, tokens, 8)
        assert result["steps"] == 5 and result["tokens"] == 68
        assert math.isfinite(result["nats"])
        assert not torch.equal(before, model.embed.weight)
        assert all(torch.isfinite(p).all() for p in model.parameters())


def test_joint_document_pass(tmp_path):
    doc = tmp_path / "sample.txt"
    doc.write_bytes(b"abcde12345")
    out = tmp_path / "joint"
    script = Path(__file__).resolve().parents[1] / "scripts" / "unified_learning.py"
    import os

    env = dict(os.environ)
    env["PYTHONPATH"] = str(script.parents[1] / "src")
    run = subprocess.run(
        [sys.executable, str(script), "--cores", "scalable", "--steps", "1",
         "--pretrain-document", str(doc), "--chunk-length", "4", "--out", str(out)],
        env=env, capture_output=True, text=True, check=True,
    )
    assert '"tokens": 9, "steps": 3' in run.stdout
    assert (out / "joint.pt").is_file()
