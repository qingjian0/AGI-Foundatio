"""Scalable ANC integration contracts with native memory."""
import torch

from agi_ai.anc_scalable import ScalableANC


def test_scalable_streaming_and_training():
    for seed in (17, 29, 43):
        torch.manual_seed(seed)
        for memory_dim in (0, 8):
            model = ScalableANC(width=32, layers=2, group_dim=8,
                                memory_dim=memory_dim)
            ids = torch.randint(256, (2, 12))
            full, _ = model(ids)
            left, state = model(ids[:, :5])
            right, _ = model(ids[:, 5:], state)
            torch.testing.assert_close(torch.cat((left, right), dim=1), full,
                                       atol=1e-5, rtol=1e-5)
            changed = ids.clone()
            changed[:, 6:] = (changed[:, 6:] + 1) % 256
            altered, _ = model(changed)
            torch.testing.assert_close(full[:, :6], altered[:, :6])
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
            loss = torch.nn.functional.cross_entropy(
                full[:, :-1].reshape(-1, 256), ids[:, 1:].reshape(-1))
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all()
                       for p in model.parameters())
            before = model.embed.weight.detach().clone()
            optimizer.step()
            assert not torch.equal(before, model.embed.weight)


def test_scalable_serial_adjoint_parity():
    import copy

    for seed in (17, 29, 43):
        torch.manual_seed(seed)
        ref = ScalableANC(width=32, layers=2, group_dim=8,
                          memory_dim=8).double()
        opt = copy.deepcopy(ref).use_serial_adjoint()
        ids = torch.randint(256, (2, 13))
        optimizers = [torch.optim.AdamW(m.parameters(), lr=0.001)
                      for m in (ref, opt)]
        for _ in range(2):
            outputs = []
            for model, optimizer in zip((ref, opt), optimizers, strict=True):
                optimizer.zero_grad()
                a, state = model(ids[:, :5])
                b, _ = model(ids[:, 5:], state)
                out = torch.cat((a, b), dim=1)
                out.square().mean().backward()
                outputs.append(out.detach())
            torch.testing.assert_close(*outputs, atol=1e-10, rtol=1e-9)
            for a, b in zip(ref.parameters(), opt.parameters(), strict=True):
                torch.testing.assert_close(a.grad, b.grad, atol=1e-10, rtol=1e-9)
            for optimizer in optimizers:
                optimizer.step()
            for a, b in zip(ref.parameters(), opt.parameters(), strict=True):
                torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-9)


def test_parallel_memory_model_training_parity():
    import copy

    import torch

    from agi_ai.anc_scalable import ScalableANC
    for seed in (17, 29, 43):
        torch.manual_seed(seed)
        reference = ScalableANC(32, 2, 8, 8).double()
        candidate = copy.deepcopy(reference)
        for block in candidate.blocks:
            block.memory.parallel_scan = True
        tokens = torch.randint(256, (2, 17))
        target = torch.randint(256, (2, 17))
        opts = [torch.optim.AdamW(m.parameters(), lr=0.001) for m in (reference,candidate)]
        for _ in range(2):
            outputs = []
            for model,opt in zip((reference,candidate),opts, strict=True):
                opt.zero_grad()
                logits,state = model(tokens[:,:7])
                tail,state = model(tokens[:,7:],state)
                logits = torch.cat((logits,tail),dim=1)
                loss = torch.nn.functional.cross_entropy(logits.flatten(0,1),target.flatten())
                loss.backward()
                outputs.append(logits.detach())
            torch.testing.assert_close(*outputs,atol=1e-10,rtol=1e-9)
            for a,b in zip(reference.parameters(),candidate.parameters(), strict=True):
                torch.testing.assert_close(a.grad,b.grad,atol=1e-10,rtol=1e-9)
            for opt in opts:
                opt.step()
            for a,b in zip(reference.parameters(),candidate.parameters(), strict=True):
                torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-9)
