import io

import torch
import torch.nn.functional as F

from agi_ai.anc_scalable import ScalableANC
from agi_ai.anc_tbptt import detach_state, document_chunks


def test_resume():
    torch.manual_seed(43)
    torch.set_num_threads(1)
    tokens = torch.randint(0, 256, (2, 41))
    chunks = list(document_chunks(tokens, 8))
    def make():
        m = ScalableANC(width=16, layers=2, group_dim=4, memory_dim=4)
        return m, torch.optim.AdamW(m.parameters(), lr=0.001)
    def step(m, o, c, s):
        o.zero_grad(set_to_none=True)
        y, s = m(c[:, :-1], s)
        loss = F.cross_entropy(y.flatten(0,1), c[:,1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
        o.step()
        return detach_state(s), loss.detach()
    m, o = make()
    s = None
    for c in chunks[:2]:
        s, _ = step(m, o, c, s)
    buf = io.BytesIO()
    torch.save({"model": m.state_dict(), "optimizer": o.state_dict(), "state": s,
                "cursor": 2, "rng": torch.get_rng_state()}, buf)
    expected = []
    for c in chunks[2:]:
        s, loss = step(m, o, c, s)
        expected.append(loss)
    buf.seek(0)
    ck = torch.load(buf, weights_only=True)
    n, p = make()
    n.load_state_dict(ck["model"])
    p.load_state_dict(ck["optimizer"])
    torch.set_rng_state(ck["rng"])
    t = ck["state"]
    for c, loss in zip(chunks[ck["cursor"]:], expected, strict=True):
        t, actual = step(n, p, c, t)
        torch.testing.assert_close(actual, loss, rtol=0, atol=0)
    for a,b in zip(m.parameters(), n.parameters(), strict=True):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
