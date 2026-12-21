"""Synthetic explicit byte slots, tied copy readout, learned delta gate."""
from copy import deepcopy

import torch
from anc_tree_lm import LM
from anc_tree_vjp import Tree
from torch import nn
from torch.nn.functional import cross_entropy, one_hot


class Memory(LM):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(32, 1)
        self.scale = nn.Parameter(torch.tensor(1.))
        self.parallel_slots = False

    def write_slots(self, k, v, slots=None):
        beta = self.gate(self.embed(k)).sigmoid()
        if slots is None:
            slots = self.w.new_zeros(len(k),32,32)
        values = one_hot(v-128,32).double()
        if self.parallel_slots == "sparse":
            return slot_sparse_scan(k-65,values,beta,slots)
        if self.parallel_slots:
            return slot_scan(k-65,values,beta,slots)
        keys = one_hot(k-65,32).double()
        for t in range(k.size(1)):
            key = keys[:,t,:,None]
            old = (key*slots).sum(1)
            slots = slots + key*(beta[:,t]*(values[:,t]-old))[:,None,:]
        return slots

    def read_slots(self, slots, q):
        return slots[torch.arange(q.numel(), device=q.device), q-65]

    def forward(self, k, v, q, mode='on'):
        prefix = torch.stack((k,v), dim=-1).flatten(1)
        seq = torch.cat((prefix,q[:,None]),1).T
        logits, direct, _, _ = super().forward(seq, True)
        self.last_full_direct = int(direct)
        self.last_chunk_error = 0.0
        if not self.training:
            all_direct = []
            for width in (3, 7, 11):
                state = self.w.new_zeros(len(k), 8, 4)
                flags = []
                for chunk in seq.split(width):
                    x = self.embed(chunk).reshape(len(chunk), len(k), 8, 4)
                    weights = self.w.expand(len(chunk), len(k), -1, -1, -1)
                    y, flag = Tree.apply(x, weights, state, 9)
                    flags.append(int(flag))
                    state = y[-1]
                last = self.head(state.flatten(1))
                torch.testing.assert_close(last, logits[-1], atol=1e-9, rtol=0)
                self.last_chunk_error = max(
                    self.last_chunk_error, (last - logits[-1]).abs().max().item())
                all_direct.extend(flags)
            logits = last[None]
            # The full scan may use its certified exact fallback. This is
            # diagnostic, not a failed chunk: the contract requires *all
            # chunks* to be direct, while retaining the full scan as oracle.
            direct = int(all(all_direct))
        if mode == 'off':
            return logits[-1], direct
        if mode == 'rotate':
            v = v.roll(1,1)
        slots = self.write_slots(k,v)
        if not self.training:
            for width in (1,3,7):
                carried = None
                for kc, vc in zip(k.split(width,1),v.split(width,1)):
                    carried = self.write_slots(kc,vc,carried)
                torch.testing.assert_close(carried,slots,atol=1e-9,rtol=0)
        read = self.read_slots(slots,q)
        bonus = nn.functional.pad(read,(128,96))
        return logits[-1]+self.scale.exp()*bonus, direct


def slot_scan(indices, values, beta, initial):
    """Parallel affine composition of explicitly addressed slot writes."""
    if indices.size(1) == 0:
        return initial
    index = indices.unsqueeze(-1)
    factors = beta.new_ones(indices.size(0),indices.size(1),initial.size(1))
    factors = factors.scatter(2, index, 1-beta)
    reverse = factors.flip(1).cumprod(1).flip(1)
    suffix = torch.cat((reverse[:, 1:], torch.ones_like(reverse[:, :1])), dim=1)
    weight = beta * suffix.gather(2, index)
    additions = torch.zeros_like(initial).scatter_add(
        1, index.expand(-1,-1,values.size(-1)), weight*values
    )
    return initial*reverse[:, 0, :, None] + additions



def slot_sparse_scan(indices, values, beta, initial):
    """Stable sort + segmented suffix products; no batch*time*slots tensor.

    No division: beta==1 (an exact overwrite) and beta==0 retain their
    mathematical gradients. Stable ordering preserves time within each slot.
    Accumulate at a minimum of FP32, casting only the result to state dtype.
    """
    if indices.size(1) == 0:
        return initial
    state_dtype = initial.dtype
    work_dtype = torch.promote_types(torch.promote_types(beta.dtype, values.dtype),
                                     initial.dtype)
    if work_dtype in (torch.float16, torch.bfloat16):
        work_dtype = torch.float32
    beta, values, initial = (x.to(work_dtype) for x in (beta, values, initial))
    order = indices.argsort(dim=1, stable=True)
    ids = indices.gather(1, order)
    b = beta.squeeze(-1).gather(1, order)
    product = 1 - b
    step = 1
    length = ids.size(1)
    while step < length:
        same = ids[:, :-step] == ids[:, step:]
        combined = product[:, :-step] * torch.where(
            same, product[:, step:], torch.ones_like(product[:, step:]))
        product = torch.cat((combined, product[:, -step:]), dim=1)
        step *= 2
    same_next = ids[:, :-1] == ids[:, 1:]
    suffix = torch.cat((torch.where(same_next, product[:, 1:],
                        torch.ones_like(product[:, 1:])),
                        torch.ones_like(product[:, :1])), dim=1)
    first = torch.cat((torch.ones_like(ids[:, :1], dtype=torch.bool),
                       ~same_next), dim=1)
    # Scatter exactly one product per addressed slot. Unaddressed slots = 1.
    retained = torch.zeros_like(initial[:, :, 0]).scatter_add(
        1, ids, torch.where(first, product, torch.zeros_like(product)))
    touched = torch.zeros_like(retained, dtype=torch.bool).scatter(1, ids, True)
    retention = torch.where(touched, retained, torch.ones_like(retained))
    ordered_values = values.gather(1, order.unsqueeze(-1).expand_as(values))
    additions = torch.zeros_like(initial).scatter_add(
        1, ids.unsqueeze(-1).expand_as(values),
        (b * suffix).unsqueeze(-1) * ordered_values)
    return (retention.unsqueeze(-1) * initial + additions).to(state_dtype)


class SlotAdjoint(torch.autograd.Function):
    """First-order analytic VJP, independent of the scan autograd graph."""
    @staticmethod
    def forward(ctx, ids, values, beta, initial):
        state = initial.clone()
        prev = torch.empty_like(values)
        rows = torch.arange(ids.size(0), device=ids.device)
        for t in range(ids.size(1)):
            j = ids[:, t]
            prev[:, t] = state[rows, j]
            state[rows, j] = (1-beta[:, t])*prev[:, t]+beta[:, t]*values[:, t]
        ctx.save_for_backward(ids, values, beta, prev)
        return state

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        ids, values, beta, prev = ctx.saved_tensors
        g = grad.clone()
        gv, gb = torch.empty_like(values), torch.empty_like(beta)
        rows = torch.arange(ids.size(0), device=ids.device)
        for t in reversed(range(ids.size(1))):
            j = ids[:, t]
            q = g[rows, j]
            gv[:, t] = beta[:, t]*q
            gb[:, t] = (q*(values[:, t]-prev[:, t])).sum(-1, keepdim=True)
            g[rows, j] = (1-beta[:, t])*q
        return None, gv, gb, g


class SlotParallelAdjoint(SlotAdjoint):
    """Reference forward, segmented parallel analytic backward (FP64 contract)."""
    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        ids, values, beta, prev, *cached = ctx.saved_tensors
        if ids.size(1) == 0:
            return None, torch.zeros_like(values), torch.zeros_like(beta), grad
        if not cached:
            order = ids.argsort(dim=1, stable=True)
            keys = ids.gather(1, order)
            inverse = order.argsort(dim=1)
        else:
            order, keys, inverse = cached
        b = beta.squeeze(-1).gather(1, order)
        # Reverse the segmented affine tree with zero additive term.
        rev = (1-b).flip(1).unsqueeze(-1)
        prod = segmented_product_prefix(keys.flip(1), rev)
        prod = prod.squeeze(-1).flip(1)
        same = keys[:, :-1] == keys[:, 1:]
        suffix = torch.cat((torch.where(same, prod[:, 1:],
                            torch.ones_like(prod[:, 1:])),
                            torch.ones_like(prod[:, :1])), dim=1)
        q = grad.gather(1, keys.unsqueeze(-1).expand_as(values))*suffix.unsqueeze(-1)
        q = q.gather(1, inverse.unsqueeze(-1).expand_as(values))
        first = torch.cat((torch.ones_like(keys[:, :1], dtype=torch.bool), ~same), dim=1)
        retention = torch.zeros_like(grad[:, :, 0]).scatter_add(
            1, keys, torch.where(first, prod, torch.zeros_like(prod)))
        touched = torch.zeros_like(retention, dtype=torch.bool).scatter(1, keys, True)
        retention = torch.where(touched, retention, torch.ones_like(retention))
        return None, beta*q, (q*(values-prev)).sum(-1, keepdim=True), grad*retention.unsqueeze(-1)


def segmented_product_prefix(keys, a):
    """Linear-work inclusive segmented product without additive tensors."""
    n = keys.size(1)
    if n <= 1:
        return a
    m = n // 2
    left, right = slice(0, 2*m, 2), slice(1, 2*m, 2)
    same = (keys[:, left] == keys[:, right]).unsqueeze(-1)
    pairs = a[:, right]*torch.where(same,a[:, left],torch.ones_like(a[:, left]))
    odd = segmented_product_prefix(keys[:, right],pairs)
    k = keys[:, 2::2]
    q = k.size(1)
    same = (k == keys[:, 1:2*q:2]).unsqueeze(-1)
    even = a[:, 2::2]*torch.where(same,odd[:, :q],torch.ones_like(odd[:, :q]))
    out = torch.empty_like(a)
    out[:, ::2] = torch.cat((a[:, :1],even),dim=1)
    out[:, 1::2] = odd
    return out


def affine_tree_prefix(keys, a, z):
    """Work-efficient inclusive segmented affine scan, arbitrary length."""
    n = keys.size(1)
    if n <= 1:
        return a, z
    pairs = n // 2
    left = slice(0, 2*pairs, 2)
    right = slice(1, 2*pairs, 2)
    same = (keys[:, left] == keys[:, right]).unsqueeze(-1)
    ra = a[:, right]*torch.where(same,a[:, left],torch.ones_like(a[:, left]))
    rz = z[:, right]+a[:, right]*torch.where(same,z[:, left],torch.zeros_like(z[:, left]))
    pa,pz = affine_tree_prefix(keys[:, right],ra,rz)
    # Even endpoints receive the prefix of the preceding pair if same key.
    k = keys[:, 2::2]
    m = k.size(1)
    same = (k == keys[:, 1:2*m:2]).unsqueeze(-1)
    ea = a[:, 2::2]*torch.where(same,pa[:, :m],torch.ones_like(pa[:, :m]))
    ez = z[:, 2::2]+a[:, 2::2]*torch.where(same,pz[:, :m],torch.zeros_like(pz[:, :m]))
    ea = torch.cat((a[:, :1],ea),dim=1)
    ez = torch.cat((z[:, :1],ez),dim=1)
    out_a,out_z = torch.empty_like(a),torch.empty_like(z)
    out_a[:, ::2],out_a[:, 1::2] = ea,pa
    out_z[:, ::2],out_z[:, 1::2] = ez,pz
    return out_a,out_z


class SlotBidirectionalAdjoint(SlotParallelAdjoint):
    """Parallel segmented affine prefix and analytic suffix VJP, FP64 oracle."""
    @staticmethod
    def forward(ctx, ids, values, beta, initial):
        if ids.size(1) == 0:
            ctx.save_for_backward(ids, values, beta, values)
            return initial.clone()
        order = ids.argsort(dim=1, stable=True)
        keys = ids.gather(1, order)
        index = order.unsqueeze(-1).expand_as(values)
        b = beta.gather(1, order.unsqueeze(-1))
        a = 1-b
        z = b*values.gather(1, index)
        a, z = affine_tree_prefix(keys, a, z)
        start = initial.gather(1,keys.unsqueeze(-1).expand_as(values))
        states = a*start+z
        same = (keys[:, 1:] == keys[:, :-1]).unsqueeze(-1)
        prev = torch.cat((start[:, :1],torch.where(same,states[:, :-1],start[:, 1:])),dim=1)
        inverse = torch.empty_like(order).scatter(1, order,
            torch.arange(order.size(1), device=order.device).expand_as(order))
        prev = prev.gather(1,inverse.unsqueeze(-1).expand_as(values))
        ctx.save_for_backward(ids,values,beta,prev,order,keys,inverse)
        # Only the final prefix in each segment contributes to its slot.
        last = torch.cat((~same, torch.ones_like(same[:, :1])), dim=1) if keys.size(1)>1 else torch.ones_like(b,dtype=torch.bool)
        final = torch.zeros_like(initial).scatter_add(
            1, keys.unsqueeze(-1).expand_as(values),
            torch.where(last, states, torch.zeros_like(states)))
        touched = torch.zeros_like(initial[:, :, 0],dtype=torch.bool).scatter(1,keys,True)
        return torch.where(touched.unsqueeze(-1),final,initial)


def sparse_slot_contract(seed, device="cpu"):
    """Exact overwrite, empty, collisions, wide address space and gradient parity."""
    rng = torch.Generator().manual_seed(7300 + seed)
    for slots, length, pattern in ((8, 1, "random"), (32, 129, "random"),
                                  (4, 257, "collision"), (512, 257, "random"),
                                  (16, 1024, "random"), (32, 129, "interleave")):
        idx = torch.randint(0, slots, (2, length), generator=rng)
        if pattern == "collision":
            idx.zero_()
        if pattern == "interleave":
            idx = torch.arange(length).remainder(2).expand(2, -1)
        value = torch.randn(2, length, 4, generator=rng, dtype=torch.double)
        beta = torch.rand(2, length, 1, generator=rng, dtype=torch.double)
        beta[:, ::7] = 1.
        beta[:, 1::7] = 0.
        initial = torch.randn(2, slots, 4, generator=rng, dtype=torch.double)
        idx = idx.to(device)
        args = [a.to(device).requires_grad_() for a in (value, beta, initial)]
        y = slot_reference(idx, *args)
        z = slot_sparse_scan(idx, *args)
        torch.testing.assert_close(z, y, atol=1e-9, rtol=0)
        cotangent = torch.randn(y.shape, generator=rng, dtype=torch.double).to(device)
        expected = torch.autograd.grad(y, args, cotangent)
        actual = torch.autograd.grad(z, args, cotangent)
        analytic = SlotAdjoint.apply(idx, *args)
        torch.testing.assert_close(analytic, y, atol=1e-9, rtol=0)
        analytic_grads = torch.autograd.grad(analytic, args, cotangent)
        from torch.utils.checkpoint import checkpoint
        def saved_bytes(fn, args=args, cotangent=cotangent):
            sizes = {}
            def pack(t):
                storage = t.untyped_storage()
                if storage.nbytes():
                    sizes[(str(t.device), storage.data_ptr())] = storage.nbytes()
                return t
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                result = fn()
            torch.autograd.grad(result, args, cotangent)
            return sum(sizes.values())
        full_bytes = saved_bytes(lambda idx=idx, args=args: SlotBidirectionalAdjoint.apply(idx, *args))
        remat_bytes = saved_bytes(lambda idx=idx, args=args: checkpoint(
            SlotBidirectionalAdjoint.apply, idx, *args, use_reentrant=False))
        print("slot_saved_storage_bytes", idx.shape, full_bytes, remat_bytes)
        import statistics as _stats
        import time as _clock

        def peak_cuda_bytes(fn, idx=idx, args=args, cotangent=cotangent):
            if not idx.is_cuda:
                return None
            device = idx.device
            torch.cuda.synchronize(device)
            baseline = torch.cuda.memory_allocated(device)
            reserved_baseline = torch.cuda.memory_reserved(device)
            torch.cuda.reset_peak_memory_stats(device)
            torch.autograd.grad(fn(), args, cotangent)
            torch.cuda.synchronize(device)
            allocated = torch.cuda.max_memory_allocated(device)
            reserved = torch.cuda.max_memory_reserved(device)
            assert allocated >= baseline
            return {"baseline": baseline, "allocated": allocated,
                        "incremental": allocated-baseline,
                        "reserved_baseline": reserved_baseline,
                        "reserved": reserved,
                        "reserved_incremental": max(0, reserved-reserved_baseline)}
        def measure(fn, idx=idx, args=args, cotangent=cotangent):
            def sync():
                if idx.is_cuda:
                    torch.cuda.synchronize(idx.device)
            for _ in range(2):
                torch.autograd.grad(fn(), args, cotangent)
            samples = []
            for _ in range(5):
                sync()
                start = _clock.perf_counter()
                torch.autograd.grad(fn(), args, cotangent)
                sync()
                samples.append(_clock.perf_counter()-start)
            return _stats.median(samples)
        full_time = measure(lambda idx=idx, args=args: SlotBidirectionalAdjoint.apply(idx, *args))
        remat_time = measure(lambda idx=idx, args=args: checkpoint(
            SlotBidirectionalAdjoint.apply, idx, *args, use_reentrant=False))
        print("slot_adjoint_timing", tuple(idx.shape), str(idx.device),
              full_time, remat_time, full_bytes, remat_bytes)

        rematerialized = checkpoint(SlotBidirectionalAdjoint.apply, idx, *args,
                                    use_reentrant=False)
        torch.testing.assert_close(rematerialized, y, atol=1e-9, rtol=0)
        for left, right in zip(expected, torch.autograd.grad(rematerialized, args, cotangent)):
            torch.testing.assert_close(left, right, atol=1e-9, rtol=0)
        def chunked_remat(width, args=args, idx=idx):
            values, beta, state = args
            for start in range(0, idx.size(1), width):
                stop = start + width
                state = checkpoint(SlotBidirectionalAdjoint.apply,
                    idx[:, start:stop], values[:, start:stop],
                    beta[:, start:stop], state, use_reentrant=False)
            return state
        print("slot_cuda_peak", seed, tuple(idx.shape), "full",
              peak_cuda_bytes(lambda idx=idx, args=args: SlotBidirectionalAdjoint.apply(idx, *args)))
        print("slot_cuda_peak", seed, tuple(idx.shape), "remat",
              peak_cuda_bytes(lambda idx=idx, args=args: checkpoint(
                  SlotBidirectionalAdjoint.apply, idx, *args, use_reentrant=False)))
        candidates = [("full", full_bytes, full_time),
                      ("remat", remat_bytes, remat_time)]
        if idx.size(1):
            for width in (1, 3, 7, 32):
                chunked = chunked_remat(width)
                torch.testing.assert_close(chunked, y, atol=1e-9, rtol=0)
                for left, right in zip(expected, torch.autograd.grad(chunked, args, cotangent)):
                    torch.testing.assert_close(left, right, atol=1e-9, rtol=0)
                size = saved_bytes(lambda width=width: chunked_remat(width))
                elapsed = measure(lambda width=width: chunked_remat(width))
                candidates.append((f"chunk_{width}", size, elapsed))
                print("slot_cuda_peak", seed, tuple(idx.shape), f"chunk_{width}",
                      peak_cuda_bytes(lambda width=width: chunked_remat(width)))
                print("slot_chunked_remat", tuple(idx.shape), width, size, elapsed)
        frontier = [p for p in candidates if not any(
            q[1] <= p[1] and q[2] <= p[2] and
            (q[1] < p[1] or q[2] < p[2]) for q in candidates)]
        for budget in sorted({p[1] for p in candidates}):
            feasible = [p for p in candidates if p[1] <= budget]
            chosen = min(feasible, key=lambda p: (p[2], p[1], p[0]))
            assert chosen in frontier
            assert chosen[1] <= budget
            print("slot_budget_choice", seed, tuple(idx.shape), budget, chosen)
        print("slot_pareto_frontier", seed, tuple(idx.shape), frontier)
        bidirectional = SlotBidirectionalAdjoint.apply(idx, *args)
        torch.testing.assert_close(bidirectional, y, atol=1e-9, rtol=0)
        for left, right in zip(expected, torch.autograd.grad(bidirectional, args, cotangent)):
            torch.testing.assert_close(left, right, atol=1e-9, rtol=0)
        parallel = SlotParallelAdjoint.apply(idx, *args)
        torch.testing.assert_close(parallel, y, atol=1e-9, rtol=0)
        for left, right in zip(expected, torch.autograd.grad(parallel, args, cotangent)):
            torch.testing.assert_close(left, right, atol=1e-9, rtol=0)

        for left, right in zip(expected, analytic_grads):
            torch.testing.assert_close(left, right, atol=1e-9, rtol=0)

        for left, right in zip(expected, actual):
            torch.testing.assert_close(left, right, atol=1e-9, rtol=0)
        print({"seed": seed, "sparse_slots": slots, "length": length, "pattern": pattern,
                   "output_error": (y-z).abs().max().item(),
                   "gradient_error": max((l-r).abs().max().item()
                                      for l,r in zip(expected,actual))},flush=True)
    target_device = torch.device(device)
    # rng is a CPU generator. Draw on CPU before moving to the target
    # device; passing it directly to CUDA torch.randn is invalid.
    initial = torch.randn(2, 32, 4, generator=rng, dtype=torch.double).to(
        target_device).requires_grad_()
    empty_ids = torch.empty(2, 0, dtype=torch.long, device=target_device)
    empty_values = initial.new_empty(2, 0, 4).requires_grad_()
    empty_beta = initial.new_empty(2, 0, 1).requires_grad_()
    empty = slot_sparse_scan(empty_ids, empty_values, empty_beta, initial)
    assert empty is initial
    # Empty state transition must be the identity and preserve the
    # cotangent of the initial state for every analytic VJP backend.
    cotangent = torch.randn(initial.shape, generator=rng,
                            dtype=torch.double).to(target_device)
    for backend in (SlotAdjoint, SlotParallelAdjoint, SlotBidirectionalAdjoint):
        result = backend.apply(empty_ids, empty_values, empty_beta, initial)
        torch.testing.assert_close(result, initial, atol=0, rtol=0)
        gv, gb, gi = torch.autograd.grad(
            result, (empty_values, empty_beta, initial), cotangent)
        assert gv.shape == empty_values.shape and gv.numel() == 0
        assert gb.shape == empty_beta.shape and gb.numel() == 0
        torch.testing.assert_close(gi, cotangent, atol=0, rtol=0)
    print({"seed": seed, "device": str(target_device), "empty_vjp_backends": 3,
               "initial_cotangent_exact": True}, flush=True)
    # Compare dense/sparse forward on a wider workload, avoiding slow
    # sequential reference here. Earlier probes establish both paths' parity.
    from statistics import median
    from time import perf_counter

    with torch.no_grad():
        device_rng = torch.Generator(device=target_device).manual_seed(8300 + seed)
        for slots, length in ((32, 1024), (1024, 2048), (4096, 2048)):
            idx = torch.randint(0, slots, (2, length), generator=device_rng,
                                device=target_device)
            args = (torch.randn(2, length, 4, generator=device_rng, dtype=torch.double,
                                device=target_device),
                    torch.rand(2, length, 1, generator=device_rng, dtype=torch.double,
                               device=target_device),
                    torch.zeros(2, slots, 4, dtype=torch.double,
                                device=target_device))
            y, z = slot_scan(idx, *args), slot_sparse_scan(idx, *args)
            torch.testing.assert_close(z,y,atol=1e-9,rtol=0)
            times = {}
            for name,fn in (("dense",slot_scan),("sparse",slot_sparse_scan)):
                for _ in range(2):
                    fn(idx,*args)
                if target_device.type == "cuda":
                    torch.cuda.synchronize(target_device)
                samples = []
                for _ in range(5):
                    start = perf_counter()
                    fn(idx,*args)
                    if target_device.type == "cuda":
                        torch.cuda.synchronize(target_device)
                    samples.append((perf_counter()-start)*1000)
                times[name] = median(samples)
            print({"seed": seed,"sparse_bench_slots": slots,"length": length,
                       "milliseconds": times,"speedup": times["dense"]/times["sparse"],
                       "dense_factor_elements": 2*slots*length,
                       "sparse_factor_elements": 2*length},flush=True)


def slot_reference(indices, values, beta, initial):
    keys = one_hot(indices,initial.size(1)).to(initial.dtype)
    slots = initial
    for t in range(indices.size(1)):
        key = keys[:,t,:,None]
        old = (key*slots).sum(1)
        slots = slots + key*(beta[:,t]*(values[:,t]-old))[:,None,:]
    return slots


def slot_scan_contract(seed):
    """Compare forward and all continuous input gradients; time only writes."""
    from statistics import median
    from time import perf_counter

    rng = torch.Generator().manual_seed(3000+seed)
    # Empty streams must preserve the initial slot state without allocating
    # address-dependent intermediates. This is required for chunk boundaries.
    empty_index = torch.empty(8, 0, dtype=torch.long)
    empty_values = torch.empty(8, 0, 16, dtype=torch.double)
    empty_beta = torch.empty(8, 0, 1, dtype=torch.double)
    empty_initial = torch.randn(8, 32, 16, generator=rng, dtype=torch.double)
    for scan in (slot_scan, slot_sparse_scan):
        result = scan(empty_index, empty_values, empty_beta, empty_initial)
        assert result is empty_initial
        torch.testing.assert_close(result, empty_initial)
    torch.testing.assert_close(
        slot_reference(empty_index, empty_values, empty_beta, empty_initial),
        empty_initial)
    for length in (1,17,128):
        index = torch.randint(0,32,(8,length),generator=rng)
        args = [torch.randn(8,length,16,generator=rng,dtype=torch.double),
                torch.rand(8,length,1,generator=rng,dtype=torch.double),
                torch.randn(8,32,16,generator=rng,dtype=torch.double)]
        args = [a.requires_grad_() for a in args]
        y = slot_reference(index,*args)
        z = slot_scan(index,*args)
        torch.testing.assert_close(z,y,atol=1e-9,rtol=0)
        cotangent = torch.randn(y.shape,generator=rng,dtype=torch.double)
        expected = torch.autograd.grad(y,args,cotangent)
        actual = torch.autograd.grad(z,args,cotangent)
        for left,right in zip(expected,actual):
            torch.testing.assert_close(left,right,atol=1e-9,rtol=0)
        print({"seed": seed,"slot_scan_length": length,
                   "output_error": (y-z).abs().max().item(),
                   "gradient_error": max((l-r).abs().max().item()
                                      for l,r in zip(expected,actual))},flush=True)
    with torch.no_grad():
        for length in (17,128,1024):
            index = torch.randint(0,32,(32,length),generator=rng)
            args = (torch.randn(32,length,32,generator=rng,dtype=torch.double),
                    torch.rand(32,length,1,generator=rng,dtype=torch.double),
                    torch.zeros(32,32,32,dtype=torch.double))
            times = {}
            for name,fn in (("reference",slot_reference),("scan",slot_scan)):
                fn(index,*args)
                samples = []
                for _ in range(7):
                    start = perf_counter()
                    fn(index,*args)
                    samples.append((perf_counter()-start)*1000)
                times[name] = median(samples)
            print({"seed": seed,"slot_benchmark_length": length,"ms": times,
                       "speedup": times["reference"]/times["scan"]},flush=True)



def sparse_slot_precision_contract():
    """Counterexample: 1-beta rounds to one in half/bfloat16 before scanning."""
    import math
    for dtype, output_atol in ((torch.float16, 5e-4), (torch.bfloat16, 3e-3)):
        length = 8193
        idx = torch.zeros(1, length, dtype=torch.long)
        beta = torch.full((1, length, 1), 1e-4, dtype=dtype)
        values = torch.full((1, length, 1), .75, dtype=dtype)
        initial = torch.full((1, 1, 1), .25, dtype=dtype)
        b = beta[0,0,0].item()
        assert (1-beta == 1).all()
        expected = .75 + (.25-.75)*math.exp(length*math.log1p(-b))
        actual = slot_sparse_scan(idx, values, beta, initial)
        assert actual.dtype == dtype
        error = abs(actual.item() - expected)
        assert error <= output_atol, (dtype, actual.item(), expected, error)
        # Compare every input gradient to a double sequential oracle, rounded
        # to the respective input dtype. This checks the cast-back VJP path.
        rng = torch.Generator().manual_seed(520)
        idx = torch.randint(0, 8, (2, 41), generator=rng)
        vals = torch.randn(2,41,4,generator=rng,dtype=torch.double).to(dtype)
        gates = torch.rand(2,41,1,generator=rng,dtype=torch.double).to(dtype)
        gates[:,::5] = 1
        gates[:,1::5] = 0
        state = torch.randn(2,8,4,generator=rng,dtype=torch.double).to(dtype)
        low = [a.requires_grad_() for a in (vals,gates,state)]
        high = [a.detach().double().requires_grad_() for a in low]
        y = slot_sparse_scan(idx,*low)
        ref = slot_reference(idx,*high)
        cot = torch.randn(y.shape,generator=rng,dtype=torch.double).to(dtype)
        gy = torch.autograd.grad(y,low,cot)
        gr = torch.autograd.grad(ref,high,cot.double())
        # Work is FP32 and the values are rounded to the low-precision dtype;
        # threshold covers at most ordinary low-precision rounding, not a
        # relaxation of the existing FP64 tests.
        eps = torch.finfo(dtype).eps
        for got,want in zip(gy,gr):
            torch.testing.assert_close(got.double(),want,atol=eps,rtol=eps)
        torch.testing.assert_close(y.double(),ref,atol=eps,rtol=eps)
        print({"slot_precision": str(dtype), "length": length,
                   "expected": expected, "actual": actual.item(), "error": error,
                   "max_gradient_error": max((a.double()-b).abs().max().item()
                                          for a,b in zip(gy,gr))},flush=True)


def draw(r,b,n):
    # All values distinct. The overwritten key is followed by two distractors.
    keys = torch.rand(b,32,generator=r).argsort(1)[:,:n]+65
    values = torch.rand(b,32,generator=r).argsort(1)[:,:n+1]+128
    k = torch.cat((keys[:,:-2],keys[:,:1],keys[:,-2:]),1)
    return k,values,keys[:,0],keys[:,1]


def run(seed):
    slot_scan_contract(seed)
    sparse_slot_contract(seed)
    torch.manual_seed(seed)
    reference = Memory().double()
    m = deepcopy(reference)
    m.parallel_slots = "sparse"
    opt_ref = torch.optim.AdamW(reference.parameters(),lr=.03)
    opt = torch.optim.AdamW(m.parameters(),lr=.03)
    rng = torch.Generator().manual_seed(seed)
    direct = 0
    peaks = {"logits": 0.,"grad": 0.,"weight": 0.,"loss": 0.}
    for i in range(80):
        k,v,q,u = draw(rng,32,4)
        keep = torch.rand(32,generator=rng)<.5
        query = torch.where(keep,u,q)
        target = torch.where(keep,v[:,1],v[:,-3])
        pred_ref,ok_ref = reference(k,v,query)
        pred,ok = m(k,v,query)
        assert ok == ok_ref
        direct += ok
        torch.testing.assert_close(pred,pred_ref,atol=1e-9,rtol=0)
        peaks["logits"] = max(peaks["logits"],(pred-pred_ref).abs().max().item())
        loss_ref = cross_entropy(pred_ref,target)
        loss = cross_entropy(pred,target)
        torch.testing.assert_close(loss,loss_ref,atol=1e-9,rtol=0)
        peaks["loss"] = max(peaks["loss"],abs(loss.item()-loss_ref.item()))
        opt_ref.zero_grad()
        opt.zero_grad()
        loss_ref.backward()
        loss.backward()
        for left,right in zip(reference.parameters(),m.parameters()):
            assert (left.grad is None) == (right.grad is None)
            if left.grad is not None:
                torch.testing.assert_close(left.grad,right.grad,atol=1e-9,rtol=0)
                peaks["grad"] = max(peaks["grad"],(left.grad-right.grad).abs().max().item())
        for model in (reference,m):
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt_ref.step()
        opt.step()
        for left,right in zip(reference.parameters(),m.parameters()):
            torch.testing.assert_close(left,right,atol=1e-9,rtol=0)
            peaks["weight"] = max(peaks["weight"],(left-right).abs().max().item())
    print({"seed": seed,"slot_paired_steps": 80,"peak_errors": peaks},flush=True)
    reference.eval()
    m.eval()
    with torch.no_grad():
        # Nonorthogonal write geometry: matched correction, minimum historical interference.
        gr = torch.Generator().manual_seed(seed+2000)
        keys = torch.nn.functional.normalize(torch.randn(32,16,8,generator=gr,dtype=torch.double),dim=-1)
        hist, query = keys[:,:-1], keys[:,-1]
        cov = hist.transpose(1,2) @ hist + .1*torch.eye(8,dtype=torch.double)
        u = torch.linalg.solve(cov,query.unsqueeze(-1)).squeeze(-1)
        u = u / (u*query).sum(-1,keepdim=True)
        torch.testing.assert_close((u*query).sum(-1),torch.ones(32,dtype=torch.double),atol=1e-9,rtol=0)
        base = (hist @ query.unsqueeze(-1)).square().sum((1,2)) + .1*query.square().sum(-1)
        cost = (hist @ u.unsqueeze(-1)).square().sum((1,2)) + .1*u.square().sum(-1)
        assert (cost <= base+1e-9).all()
        print({"seed": seed,"geometry_cases": 32,"baseline_cost": base.mean().item(),"preconditioned_cost": cost.mean().item()},flush=True)
        # Independent pointer chains: values encode the next key index.
        chain_rng = torch.Generator().manual_seed(seed+1000)
        for hops in (2,4,8,16):
            for _ in range(8):
                path = torch.rand(32,32,generator=chain_rng).argsort(1)[:,:hops+1]
                k, v = path[:,:-1]+65, path[:,1:]+128
                order = torch.rand(k.shape,generator=chain_rng).argsort(1)
                k, v = k.gather(1,order), v.gather(1,order)
                slots = None
                for kc,vc in zip(k.split(3,1),v.split(3,1)):
                    slots = m.write_slots(kc,vc,slots)
                q = path[:,0]+65
                for h in range(hops):
                    q = m.read_slots(slots,q).argmax(-1)+65
                    assert (q == path[:,h+1]+65).all()
            print({"seed": seed,"hops": hops,"chains": 256,"all_steps_correct": True},flush=True)
        for n, shuffled in ((4,False),(16,False),(4,True),(16,True)):
            r = torch.Generator().manual_seed(907+n)
            totals = torch.zeros(6,dtype=torch.long)
            accepted = 0
            full_direct = 0
            peak_chunk_logit_error = 0.0
            retained_keys_checked = 0
            untouched_slots_checked = 0
            for _ in range(8):
                k,v,q,u = draw(r,32,n)
                rows = torch.arange(len(q))
                if shuffled:
                    order = torch.rand(k.shape, generator=r).argsort(1)
                    k = k.gather(1, order)
                    v = v.gather(1, order)
                match = k == q[:,None]
                assert (match.sum(1)==2).all()
                first = match.long().argmax(1)
                last = n - match.flip(1).long().argmax(1)
                old, new = v[rows,first], v[rows,last]
                kept = v[rows,(k==u[:,None]).long().argmax(1)]
                swap = v.clone()
                swap[rows,first], swap[rows,last] = new, old
                def predict(vals,query,mode='on', k=k):
                    nonlocal accepted, full_direct, peak_chunk_logit_error
                    logits,ok = m(k,vals,query,mode)
                    expected,ok_ref = reference(k,vals,query,mode)
                    peak_chunk_logit_error = max(peak_chunk_logit_error,
                        m.last_chunk_error, reference.last_chunk_error)
                    assert ok == ok_ref
                    assert m.last_full_direct == reference.last_full_direct
                    full_direct += m.last_full_direct
                    torch.testing.assert_close(logits,expected,atol=1e-9,rtol=0)
                    assert torch.isfinite(logits).all()
                    accepted += ok
                    return logits.argmax(-1)
                # Query the state without replaying the prefix. Check both
                # the historical fixed segmentation and independently drawn,
                # variable boundaries including an explicit empty chunk.
                carried = None
                for kc, vc in zip(k.split(3,1),v.split(3,1)):
                    carried = m.write_slots(kc,vc,carried)
                partition_rng = torch.Generator().manual_seed(
                    14000 + 10*seed + n + int(shuffled)*100 + _)
                variable = m.write_slots(k[:, :0], v[:, :0])
                start = 0
                while start < k.size(1):
                    width = int(torch.randint(1, 8, (), generator=partition_rng))
                    stop = min(start + width, k.size(1))
                    variable = m.write_slots(k[:, start:stop], v[:, start:stop], variable)
                    unchanged = m.write_slots(k[:, :0], v[:, :0], variable)
                    assert unchanged is variable
                    start = stop
                torch.testing.assert_close(variable, carried, atol=1e-9, rtol=0)
                assert (m.read_slots(carried,q).argmax(-1)+128 == new).all()
                assert (m.read_slots(carried,u).argmax(-1)+128 == kept).all()
                assert (m.read_slots(variable,q).argmax(-1)+128 == new).all()
                assert (m.read_slots(variable,u).argmax(-1)+128 == kept).all()
                # Audit every untouched-by-overwrite key, not just the selected u.
                # All keys other than q occur exactly once in this table.
                unique_write = k != q[:, None]
                expected_values = v[unique_write] - 128
                for slots in (carried, variable):
                    reads = slots.gather(1, (k - 65).unsqueeze(-1).expand(-1, -1, 32))
                    assert torch.equal(reads.argmax(-1)[unique_write], expected_values)
                    addressed = torch.zeros_like(slots[:, :, 0], dtype=torch.bool)
                    addressed.scatter_(1, k - 65, True)
                    assert torch.count_nonzero(slots[~addressed]).item() == 0
                retained_keys_checked += int(unique_write.sum())
                untouched_slots_checked += int((~addressed).sum())
                p = predict(v,q)
                hit = p==new
                totals += torch.stack([hit,p==old,hit & (predict(swap,q)==old),
                    predict(v,u)==kept,predict(v,q,'off')==new,
                    predict(v,q,'rotate')==new]).sum(1)
            print({"seed": seed,"shuffled": shuffled,"keys": n,"maps": 256,"train_direct": direct,
                       "train_direct_denominator": 80,"all_chunks_direct": accepted,
                       "all_chunks_direct_denominator": 40,
                       "full_direct": full_direct,"full_direct_denominator": 40,
                       "peak_chunk_logit_error": peak_chunk_logit_error,
                       "all_retained_keys_checked": retained_keys_checked,
                       "unwritten_slots_checked": untouched_slots_checked,
                       "counts": dict(zip(('new','stale','both_orders','retain','off','rotate'),
                                       totals.tolist()))},flush=True)
            assert direct == 80 and accepted == 40
            assert retained_keys_checked == 256 * (n - 1)
            assert untouched_slots_checked == 256 * (32 - n)
            assert peak_chunk_logit_error <= 1e-9
            assert totals[:4].tolist() == [256,0,256,256]
            assert totals[4] <= 25 and totals[5] == 0


if __name__ == '__main__':
    import os
    torch.set_num_threads(1)
    if os.environ.get("ANC_CUDA_CONTRACT") == "1":
        assert torch.cuda.is_available(), "CUDA contract requested without CUDA"
        for seed in (17,29,43):
            sparse_slot_contract(seed, device="cuda")
    sparse_slot_precision_contract()
    for seed in (17,29,43):
        run(seed)

