"""Reference ANC memory candidate; not a fused training kernel."""
import torch
import torch.nn.functional as F


def stable_memory_step(state, key, value, erase, write, decay):
    """Symmetric rank-one erase, bounded decay, independent value write.

    State [..., K, V], key [..., K], value/write [..., V].
    Erase [..., 1], decay [..., K], gates supplied as logits.
    The homogeneous map is nonexpansive in Frobenius norm in real arithmetic.
    """
    k = F.normalize(key, dim=-1)
    a = decay.sigmoid()
    b = erase.sigmoid()
    s = state * a.unsqueeze(-1)
    read = torch.einsum("...k,...kv->...v", k, s)
    residual = write.sigmoid() * value - b * read
    return s + k.unsqueeze(-1) * residual.unsqueeze(-2)
