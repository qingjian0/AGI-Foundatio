from __future__ import annotations

import copy

import pytest
import torch

from agi_ai.architecture_modules import (
    IterativeCore,
    MemoryController,
    MoEBlock,
    RetrievalFusion,
    SSMBlock,
    TransformerBlock,
)


@pytest.mark.parametrize(
    ("attention", "position"),
    [
        ("full", "rope"),
        ("local", "alibi"),
        ("chunked", "none"),
        ("linear", "none"),
        ("linear", "relative"),
    ],
)
def test_transformer_attention_variants_are_causal(
    attention: str, position: str
) -> None:
    torch.manual_seed(11)
    block = TransformerBlock(
        width=16,
        ffn=32,
        relative_context=12 if position == "relative" else None,
        position=position,
        attention=attention,
        window=4 if attention in {"local", "chunked"} else None,
    ).eval()
    original = torch.randn(2, 9, 16)
    changed = original.clone()
    changed[:, 6:] += torch.randn_like(changed[:, 6:]) * 5
    with torch.no_grad():
        left, right = block(original), block(changed)
    torch.testing.assert_close(left[:, :6], right[:, :6], atol=1e-6, rtol=1e-6)


def test_ssm_scan_modes_match_the_sequential_reference() -> None:
    torch.manual_seed(19)
    reference = SSMBlock(16, 8, 4, scan_mode="sequential").eval()
    x = torch.randn(2, 13, 16)
    for mode in ("chunked", "parallel"):
        candidate = SSMBlock(16, 8, 4, scan_mode=mode).eval()
        candidate.load_state_dict(copy.deepcopy(reference.state_dict()))
        with torch.no_grad():
            expected, actual = reference(x), candidate(x)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


def test_memory_is_per_example_and_writes_each_token() -> None:
    torch.manual_seed(23)
    memory = MemoryController(width=8, depth=1, memory_slots=2).eval()
    inputs = torch.randn(2, 6, 8)
    changed = inputs.clone()
    changed[1] += 20
    writes: list[torch.Tensor] = []
    handle = memory.read_write[2].register_forward_hook(
        lambda _module, _args, output: writes.append(output.detach())
    )
    with torch.no_grad():
        first = memory(inputs)
        second = memory(changed)
    handle.remove()
    torch.testing.assert_close(first[0], second[0], atol=1e-6, rtol=1e-6)
    assert len(writes) == 12
    assert memory.memory_slots == 2


def test_retrieval_index_changes_fusion_output() -> None:
    torch.manual_seed(29)
    fusion = RetrievalFusion(width=8, learned=False, cross_attention=False).eval()
    for layer in fusion.fusion:
        torch.nn.init.zeros_(layer.weight)
        torch.nn.init.zeros_(layer.bias)
    query = torch.randn(1, 3, 8)
    index = torch.randn(5, 8)
    with torch.no_grad():
        without_index = fusion(query, None)
        with_index = fusion(query, index)
    assert not torch.allclose(without_index, with_index)


def test_iterative_halting_is_per_sample() -> None:
    torch.manual_seed(31)
    core = IterativeCore(width=4, refinement="latent_recurrent", adaptive=True, steps=4)
    with torch.no_grad():
        core.halting.weight.zero_()
        core.halting.bias.zero_()
        core.halting.weight[0, 0] = 10
    inputs = torch.stack((torch.ones(3, 4), -torch.ones(3, 4)))
    core(inputs)
    assert core.last_sample_steps == (1, 4)


def test_moe_executes_only_selected_expert() -> None:
    torch.manual_seed(37)
    block = MoEBlock(width=8, ffn=16, experts=4, top_k=1)
    with torch.no_grad():
        block.router.weight.zero_()
        block.router.bias.copy_(torch.tensor([10.0, 0.0, 0.0, 0.0]))
    calls = [0, 0, 0, 0]
    handles = [
        expert.register_forward_hook(
            lambda _module, _args, _output, i=i: calls.__setitem__(i, calls[i] + 1)
        )
        for i, expert in enumerate(block.experts)
    ]
    output = block(torch.randn(2, 5, 8))
    for handle in handles:
        handle.remove()
    assert output.shape == (2, 5, 8)
    assert calls == [1, 0, 0, 0]

def test_dynamic_compute_skips_inactive_blocks() -> None:
    from agi_ai.architecture_modules import instantiate_candidate
    from scripts.compile_architecture_candidates import compile_portfolio
    from scripts.generate_architecture_candidates import generate_candidates

    candidate = next(
        item
        for item in generate_candidates()
        if item["family"] == "dynamic_compute"
        and item["factors"]["policy"] == "adaptive_depth"
    )
    compiled = next(
        item
        for item in compile_portfolio(generate_candidates())
        if item["candidate_id"] == candidate["candidate_id"]
    )
    model = instantiate_candidate(compiled).eval()
    with torch.no_grad():
        model.core["gate"].weight.zero_()
        model.core["gate"].bias.fill_(-10.0)

    calls = [0 for _ in model.core["blocks"]]
    handles = [
        block.register_forward_hook(
            lambda _module, _args, _output, i=i: calls.__setitem__(i, calls[i] + 1)
        )
        for i, block in enumerate(model.core["blocks"])
    ]
    with torch.no_grad():
        logits = model(torch.randint(0, 256, (2, 7), dtype=torch.long))
    for handle in handles:
        handle.remove()

    assert logits.shape == (2, 7, 256)
    assert model.last_executed_depth == 1
    assert calls[0] == 1
    assert all(count == 0 for count in calls[1:])



def _paired_memory_controllers(**kwargs: object) -> tuple[MemoryController, MemoryController]:
    torch.manual_seed(41)
    reference = MemoryController(width=8, depth=1, memory_slots=8, **kwargs)
    candidate = MemoryController(width=8, depth=1, memory_slots=8, **kwargs)
    candidate.load_state_dict(copy.deepcopy(reference.state_dict()))
    return reference, candidate


@pytest.mark.parametrize(
    ("left_kind", "right_kind"),
    [("fifo", "ring"), ("fifo", "key_value"), ("ring", "key_value")],
)
def test_memory_storage_kinds_change_runtime_behavior(
    left_kind: str, right_kind: str
) -> None:
    torch.manual_seed(43)
    left = MemoryController(8, 1, memory_slots=3, memory_kind=left_kind).eval()
    right = MemoryController(8, 1, memory_slots=3, memory_kind=right_kind).eval()
    right.load_state_dict(copy.deepcopy(left.state_dict()))
    inputs = torch.randn(2, 12, 8)
    with torch.no_grad():
        left_output, right_output = left(inputs), right(inputs)
    assert not torch.allclose(left_output, right_output)


@pytest.mark.parametrize(
    ("left_policy", "right_policy"),
    [("content", "cosine"), ("content", "top_k"), ("cosine", "top_k")],
)
def test_memory_read_policies_change_runtime_behavior(
    left_policy: str, right_policy: str
) -> None:
    torch.manual_seed(47)
    left = MemoryController(8, 1, memory_slots=8, read_policy=left_policy).eval()
    right = MemoryController(8, 1, memory_slots=8, read_policy=right_policy).eval()
    right.load_state_dict(copy.deepcopy(left.state_dict()))
    inputs = torch.randn(2, 12, 8)
    with torch.no_grad():
        left_output, right_output = left(inputs), right(inputs)
    assert not torch.allclose(left_output, right_output)


def test_memory_gated_write_changes_runtime_behavior() -> None:
    torch.manual_seed(53)
    append = MemoryController(8, 1, memory_slots=8, write_policy="append").eval()
    gated = MemoryController(8, 1, memory_slots=8, write_policy="gated").eval()
    gated.load_state_dict(copy.deepcopy(append.state_dict()))
    inputs = torch.randn(2, 12, 8)
    with torch.no_grad():
        append_output, gated_output = append(inputs), gated(inputs)
    assert not torch.allclose(append_output, gated_output)


def test_hierarchical_memory_tiers_and_consolidation_are_effective() -> None:
    torch.manual_seed(59)
    short = MemoryController(
        8, 1, hierarchical=True, memory_slots=40,
        tiers="working_episodic", consolidation="none",
    ).eval()
    long = MemoryController(
        8, 1, hierarchical=True, memory_slots=168,
        tiers="working_episodic_long", consolidation="none",
    ).eval()
    long.load_state_dict(copy.deepcopy(short.state_dict()))
    periodic = MemoryController(
        8, 1, hierarchical=True, memory_slots=168,
        tiers="working_episodic_long", consolidation="periodic",
    ).eval()
    periodic.load_state_dict(copy.deepcopy(short.state_dict()))
    gated = MemoryController(
        8, 1, hierarchical=True, memory_slots=168,
        tiers="working_episodic_long", consolidation="gated",
    ).eval()
    gated.load_state_dict(copy.deepcopy(short.state_dict()))
    with torch.no_grad():
        gated.read_write[3].weight.zero_()
        gated.read_write[3].bias.fill_(-10.0)
    inputs = torch.randn(2, 80, 8)
    with torch.no_grad():
        short_output = short(inputs)
        long_output = long(inputs)
        periodic_output = periodic(inputs)
        gated_output = gated(inputs)
    assert long.last_memory_tier_sizes[2] > 0
    assert short.last_memory_tier_sizes[2] == 0
    assert short.last_consolidation_events > periodic.last_consolidation_events
    assert gated.last_consolidation_events == 0
    assert not torch.allclose(short_output, long_output)
    assert not torch.allclose(long_output, periodic_output)
    assert not torch.allclose(periodic_output, gated_output)


def test_compiled_memory_candidate_passes_all_declared_factors() -> None:
    from agi_ai.architecture_modules import instantiate_candidate
    from scripts.compile_architecture_candidates import compile_portfolio
    from scripts.generate_architecture_candidates import generate_candidates

    candidates = generate_candidates()
    candidate = next(item for item in candidates if item["candidate_id"] == "EPI-006")
    compiled = next(
        item for item in compile_portfolio(candidates)
        if item["candidate_id"] == candidate["candidate_id"]
    )
    model = instantiate_candidate(compiled)
    assert model.core.memory_kind == candidate["factors"]["memory"]
    assert model.core.read_policy == candidate["factors"]["read"]
    assert model.core.write_policy == candidate["factors"]["write"]


def test_moe_balance_policies_change_dispatch_and_auxiliary_loss() -> None:
    torch.manual_seed(61)
    token_choice = MoEBlock(8, 16, 4, 1, balance="aux_loss")
    expert_choice = MoEBlock(8, 16, 4, 1, balance="expert_choice")
    expert_choice.load_state_dict(copy.deepcopy(token_choice.state_dict()))
    with torch.no_grad():
        token_choice.router.weight.zero_()
        token_choice.router.bias.zero_()
        expert_choice.router.weight.zero_()
        expert_choice.router.bias.zero_()
    inputs = torch.randn(2, 5, 8)
    token_output = token_choice(inputs)
    expert_output = expert_choice(inputs)
    assert token_choice.last_aux_loss is not None
    assert expert_choice.last_aux_loss is not None
    assert float(token_choice.last_aux_loss) > 0.0
    assert float(expert_choice.last_aux_loss) == 0.0
    assert sum(token_choice.last_expert_loads) == inputs.shape[0] * inputs.shape[1]
    assert sum(expert_choice.last_expert_loads) == 4 * 3
    assert not torch.allclose(token_output, expert_output)


def test_dynamic_compute_gate_kinds_have_distinct_runtime_paths() -> None:
    from agi_ai.architecture_modules import instantiate_candidate
    from scripts.compile_architecture_candidates import compile_portfolio
    from scripts.generate_architecture_candidates import generate_candidates

    candidates = generate_candidates()
    candidate = next(item for item in candidates if item["candidate_id"] == "DYN-001")
    compiled = next(
        item for item in compile_portfolio(candidates)
        if item["candidate_id"] == candidate["candidate_id"]
    )
    model = instantiate_candidate(compiled).eval()
    with torch.no_grad():
        model.core["gate"].weight.zero_()
        model.core["gate"].bias.fill_(-10.0)
    inputs = torch.randint(0, 256, (2, 7), dtype=torch.long)

    model.factors["gate"] = "early_exit"
    model.factors["policy"] = "adaptive_depth"
    with torch.no_grad():
        early_exit = model(inputs)
    assert model.last_executed_depth == 1

    model.factors["gate"] = "update"
    with torch.no_grad():
        update = model(inputs)
    assert model.last_executed_depth == 1
    assert not torch.allclose(early_exit, update)

    model.factors["gate"] = "token_router"
    with torch.no_grad():
        token_routed = model(inputs)
    assert model.last_executed_depth == 1
    assert all(all(depth == 1 for depth in row) for row in model.last_token_depths)
    assert not torch.allclose(early_exit, token_routed)

    model.factors["gate"] = "retain_write"
    model.factors["policy"] = "fixed_depth"
    with torch.no_grad():
        model(inputs)
    assert model.last_executed_depth == len(model.core["blocks"])


def test_recurrent_multiscale_state_uses_fast_and_slow_paths() -> None:
    from agi_ai.architecture_modules import MultiScaleRecurrent, instantiate_candidate
    from scripts.compile_architecture_candidates import compile_portfolio
    from scripts.generate_architecture_candidates import generate_candidates

    candidates = generate_candidates()
    candidate = next(
        item for item in candidates
        if item["family"] == "recurrent" and item["factors"]["state"] == "multi_scale"
    )
    compiled = next(
        item for item in compile_portfolio(candidates)
        if item["candidate_id"] == candidate["candidate_id"]
    )
    model = instantiate_candidate(compiled).eval()
    assert isinstance(model.core, MultiScaleRecurrent)
    calls = {"fast": 0, "slow": 0}
    fast_handle = model.core.fast.register_forward_hook(
        lambda *_args: calls.__setitem__("fast", calls["fast"] + 1)
    )
    slow_handle = model.core.slow.register_forward_hook(
        lambda *_args: calls.__setitem__("slow", calls["slow"] + 1)
    )
    with torch.no_grad():
        logits = model(torch.randint(0, 256, (2, 9), dtype=torch.long))
    fast_handle.remove()
    slow_handle.remove()
    assert logits.shape == (2, 9, 256)
    assert calls == {"fast": 1, "slow": 1}


def test_hybrid_interface_factors_have_distinct_runtime_behavior() -> None:
    from agi_ai.architecture_modules import HybridInterface

    kinds = (
        "cross_attention",
        "segment_state",
        "retrieval_fusion",
        "gated_read_write",
        "latent_loop",
        "multi_tier_read",
    )
    torch.manual_seed(67)
    reference = HybridInterface(8, kinds[0]).eval()
    inputs = torch.randn(2, 5, 8)
    outputs = {}
    for kind in kinds:
        module = HybridInterface(8, kind).eval()
        module.load_state_dict(copy.deepcopy(reference.state_dict()))
        with torch.no_grad():
            outputs[kind] = module(inputs)
    for index, left_kind in enumerate(kinds):
        for right_kind in kinds[index + 1 :]:
            assert not torch.allclose(outputs[left_kind], outputs[right_kind])


def test_compiled_hybrid_candidate_passes_interface_factor() -> None:
    from agi_ai.architecture_modules import HybridInterface, instantiate_candidate
    from scripts.compile_architecture_candidates import compile_portfolio
    from scripts.generate_architecture_candidates import generate_candidates

    candidates = generate_candidates()
    candidate = next(item for item in candidates if item["family"] == "hybrid")
    compiled = next(
        item for item in compile_portfolio(candidates)
        if item["candidate_id"] == candidate["candidate_id"]
    )
    model = instantiate_candidate(compiled)
    assert isinstance(model.core[-1], HybridInterface)
    assert model.core[-1].kind == candidate["factors"]["interface"]


def test_sparse_retrieval_uses_byte_token_bm25_scores() -> None:
    torch.manual_seed(71)
    fusion = RetrievalFusion(
        width=8, retriever_kind="bm25", index_kind="sparse", fusion_kind="gated"
    ).eval()
    documents = (bytes([1, 2]), bytes([3, 4]), bytes([5, 6]), bytes([7, 8]))
    term_frequency = torch.zeros(4, 256)
    for row, document in enumerate(documents):
        for token in document:
            term_frequency[row, token] += 1
    document_lengths = term_frequency.sum(dim=1)
    document_frequency = (term_frequency > 0).sum(dim=0)
    idf = torch.log(1.0 + (4 - document_frequency + 0.5) / (document_frequency + 0.5))
    index = torch.randn(4, 8)
    query_ids = torch.tensor([[1, 2, 2, 0], [3, 4, 0, 0]], dtype=torch.long)
    with torch.no_grad():
        output = fusion(
            torch.randn(2, 4, 8),
            index,
            term_frequency,
            document_lengths,
            idf,
            query_ids,
        )
    assert output.shape == (2, 4, 8)
    assert fusion.last_retrieved_indices[0][0] == 0
    assert fusion.last_retrieved_indices[1][0] == 1


def test_retrieval_index_types_select_different_documents() -> None:
    torch.manual_seed(73)
    dense = RetrievalFusion(
        8, retriever_kind="hybrid", index_kind="dense", fusion_kind="gated"
    ).eval()
    sparse = RetrievalFusion(
        8, retriever_kind="hybrid", index_kind="sparse", fusion_kind="gated"
    ).eval()
    sparse.load_state_dict(copy.deepcopy(dense.state_dict()))
    vectors = torch.eye(4, 8)
    term_frequency = torch.zeros(4, 256)
    term_frequency[0, 1] = 1
    term_frequency[1, 2] = 1
    term_frequency[2, 3] = 1
    term_frequency[3, 4] = 1
    lengths = term_frequency.sum(dim=1)
    df = (term_frequency > 0).sum(dim=0)
    idf = torch.log(1.0 + (4 - df + 0.5) / (df + 0.5))
    query_ids = torch.tensor([[1, 0, 0]], dtype=torch.long)
    query = torch.randn(1, 3, 8)
    with torch.no_grad():
        dense(query, vectors, term_frequency, lengths, idf, query_ids)
        sparse(query, vectors, term_frequency, lengths, idf, query_ids)
    assert dense.last_retrieved_indices != sparse.last_retrieved_indices


def test_retrieval_fusion_variants_have_declared_parameter_shapes() -> None:
    cross = RetrievalFusion(
        8, retriever_kind="learned", index_kind="dense", fusion_kind="cross_attention"
    )
    gated = RetrievalFusion(
        8, retriever_kind="bm25", index_kind="sparse", fusion_kind="gated"
    )
    assert cross.retriever is not None
    assert len(cross.fusion) == 4
    assert gated.retriever is None
    assert len(gated.fusion) == 2


def test_compiled_retrieval_candidate_passes_declared_factors() -> None:
    from agi_ai.architecture_modules import instantiate_candidate
    from scripts.compile_architecture_candidates import compile_portfolio
    from scripts.generate_architecture_candidates import generate_candidates

    candidates = generate_candidates()
    candidate = next(
        item for item in candidates
        if item["family"] == "retrieval_augmented" and item["factors"]["retriever"] == "bm25"
    )
    compiled = next(
        item for item in compile_portfolio(candidates)
        if item["candidate_id"] == candidate["candidate_id"]
    )
    model = instantiate_candidate(compiled)
    assert model.core.retriever_kind == candidate["factors"]["retriever"]
    assert model.core.index_kind == candidate["factors"]["index"]
    assert model.core.fusion_kind == candidate["factors"]["fusion"]
    model.set_retrieval_index(
        torch.randn(4, model.width),
        token_documents=[bytes([1, 2]), bytes([3, 4]), bytes([5, 6]), bytes([7, 8])],
    )
    assert model.retrieval_sparse_index.shape == (4, 256)
    assert model.retrieval_doc_lengths.shape == (4,)


def test_retrieval_depth_profile_controls_fusion_stack() -> None:
    shallow = RetrievalFusion(
        8, retriever_kind="learned", index_kind="dense",
        fusion_kind="gated", depth=1,
    )
    deep = RetrievalFusion(
        8, retriever_kind="learned", index_kind="dense",
        fusion_kind="gated", depth=3,
    )
    assert shallow.depth == 1
    assert deep.depth == 3
    assert len(shallow.fusion_blocks) == 1
    assert len(deep.fusion_blocks) == 3
    assert sum(p.numel() for p in deep.parameters()) > sum(
        p.numel() for p in shallow.parameters()
    )


def test_compiled_retrieval_candidate_uses_depth_profile() -> None:
    from agi_ai.architecture_modules import instantiate_candidate
    from scripts.compile_architecture_candidates import compile_portfolio
    from scripts.generate_architecture_candidates import generate_candidates

    candidates = generate_candidates()
    candidate = next(
        item for item in candidates
        if item["family"] == "retrieval_augmented"
        and item["factors"]["depth_profile"] == "deep"
    )
    compiled = next(
        item for item in compile_portfolio(candidates)
        if item["candidate_id"] == candidate["candidate_id"]
    )
    model = instantiate_candidate(compiled)
    assert model.core.depth == compiled["compiled_graph"]["depth"]


def test_moe_depth_profile_controls_number_of_sparse_blocks() -> None:
    from agi_ai.architecture_modules import MoEStack, instantiate_candidate
    from scripts.compile_architecture_candidates import compile_portfolio
    from scripts.generate_architecture_candidates import generate_candidates

    candidates = generate_candidates()
    candidate = next(
        item for item in candidates
        if item["family"] == "mixture_of_experts"
        and item["factors"]["depth_profile"] == "deep"
    )
    compiled = next(
        item for item in compile_portfolio(candidates)
        if item["candidate_id"] == candidate["candidate_id"]
    )
    model = instantiate_candidate(compiled)
    assert isinstance(model.core, MoEStack)
    assert len(model.core.blocks) == compiled["compiled_graph"]["depth"]


def test_context_profile_limits_runtime_sequence_length() -> None:
    from agi_ai.architecture_modules import instantiate_candidate
    from scripts.compile_architecture_candidates import compile_portfolio
    from scripts.generate_architecture_candidates import generate_candidates

    candidates = generate_candidates()
    short_candidate = next(
        item for item in candidates
        if item["family"] == "transformer" and item["factors"]["context_profile"] == "short"
    )
    long_candidate = next(
        item for item in candidates
        if item["family"] == "transformer" and item["factors"]["context_profile"] == "long"
    )
    compiled = compile_portfolio(candidates)
    short_graph = next(item for item in compiled if item["candidate_id"] == short_candidate["candidate_id"])
    long_graph = next(item for item in compiled if item["candidate_id"] == long_candidate["candidate_id"])
    short_model = instantiate_candidate(short_graph).eval()
    long_model = instantiate_candidate(long_graph).eval()
    inputs = torch.randint(0, 256, (1, 160), dtype=torch.long)
    with torch.no_grad():
        short_logits = short_model(inputs)
        long_logits = long_model(inputs)
    assert short_model.context_length == short_graph["compiled_graph"]["context_length"] == 128
    assert long_model.context_length == long_graph["compiled_graph"]["context_length"] == 256
    assert short_logits.shape == (1, 128, 256)
    assert long_logits.shape == (1, 160, 256)
