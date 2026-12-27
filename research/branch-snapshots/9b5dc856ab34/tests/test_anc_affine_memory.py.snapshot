"""CPU algebra regression; no throughput or CUDA evidence."""
import torch

from agi_ai.anc_omega import ANCOmegaModel, ANCOmegaState
from test_anc_omega import tiny_candidate


def test_affine_memory_path(tmp_path):
    _, candidate = tiny_candidate(tmp_path)
    torch.manual_seed(23)
    models = [ANCOmegaModel(candidate, activation_checkpoint_chunk_size=8,
                            parallel_memory_scan=parallel).double()
              for parallel in (False, True)]
    models[1].load_state_dict(models[0].state_dict())
    ids = torch.randint(0, 256, (2, 19))
    carry = tuple(tuple(torch.randn_like(x) for x in group)
                  for group in vars(models[0].initial_state(2)).values())
    results = []
    for model in models:
        state = ANCOmegaState(*(tuple(x.clone().requires_grad_() for x in group) for group in carry))
        embedded = []
        handle = model.embedding.register_forward_hook(lambda module, args, output: embedded.append(output))
        logits, final = model(ids, state, return_state=True)
        handle.remove()
        outs = (logits, *final.layers, *final.fast_memory, *final.slow_memory)
        inputs = (*embedded, *state.layers, *state.fast_memory, *state.slow_memory, *model.parameters())
        grads = torch.autograd.grad(sum(y.square().mean() for y in outs), inputs)
        results.append(outs + grads)
    torch.testing.assert_close(*results, rtol=1e-9, atol=1e-11)
