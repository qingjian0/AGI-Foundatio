import math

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
