"""Validate local causal mask semantics on the actual native attention operator."""
import torch
from unittest.mock import patch

from agi_ai.lm100m.model import AGI100MLM, LMConfig, F

torch.manual_seed(7)
cfg = LMConfig(vocab_size=64, hidden_size=32, n_heads=4, n_layers=1,
               ffn_hidden_size=48, max_seq_len=128)
full = AGI100MLM(cfg).eval()
local = AGI100MLM(cfg, attention_window=64).eval()
local.load_state_dict(full.state_dict(), strict=True)
assert full.trainable_parameter_count() == local.trainable_parameter_count()
x = torch.randint(64,(1,65))
with torch.no_grad():
    torch.testing.assert_close(full(x[:,:64])["logits"],local(x[:,:64])["logits"],atol=0,rtol=0)
    with patch.object(F,"scaled_dot_product_attention",wraps=F.scaled_dot_product_attention) as sdpa:
        local(x)
        m = sdpa.call_args.kwargs["attn_mask"]
        assert not sdpa.call_args.kwargs["is_causal"]
        assert not m[0,1] and m[0,0] and not m[64,0] and m[64,1] and m[64,64]
        r,c = torch.where(m)
        assert (r>=c).all() and ((r-c)<64).all() and int(m.sum()) == sum(min(i+1,64) for i in range(65))
print("W64 causal mask: current included, at most 63 previous positions, short exact, matched parameters")
