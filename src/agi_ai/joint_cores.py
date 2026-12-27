"""Shared model names, factories and byte output adapters for research runners."""
from types import SimpleNamespace

from torch import nn

from agi_ai.anc_mixer import ANCMixer
from agi_ai.anc_omega import ANCOmegaModel
from agi_ai.foundation import FoundationModel
from agi_ai.foundation_memory import FoundationMemoryModel
from agi_ai.scaled_foundation import ScaledRecurrentModel
from agi_ai.sparse_expert_foundation import SparseExpertFoundation

ANC_FAMILIES = ("omega", "scalable", "stable", "ridge")
DEFAULT_CORES = (*ANC_FAMILIES, "a", "b", "c")
MATCHED_FACTORIES = {"dense": ScaledRecurrentModel, "sparse": SparseExpertFoundation}


def _mixer():
    config = SimpleNamespace(hidden_size=32, n_heads=4, linear_bias=False, anc_chunk_size=0)
    return nn.Sequential(nn.Embedding(256, 32), ANCMixer(config), nn.Linear(32, 256))


BYTE_FACTORIES = {
    "a": FoundationModel, "b": FoundationMemoryModel, "mixer": _mixer, **MATCHED_FACTORIES,
}
# The last two are history-dependent, with dedicated adapters in Collective.
ALL_CORES = (*ANC_FAMILIES, *BYTE_FACTORIES, "genesis", "c")

SPEC = {"family": "anc_omega", "parameter_target": 21504, "parameter_tolerance_pct": 0,
            "factors": {"hidden_width": 32, "group_dim": 8, "feed_forward_width": 64,
                         "depth": 2, "context": 32, "contraction_bound": 0.9,
                         "recurrent_update": "grouped_tanh_exact", "position": "recurrent_order"}}


def build_model(family):
    if family not in ANC_FAMILIES:
        raise ValueError(f"unsupported ANC family: {family}")
    if family == "omega":
        return ANCOmegaModel(SPEC, activation_checkpoint_chunk_size=None), SPEC
    if family == "ridge":
        from agi_ai.anc_adaptive_ridge_model import AdaptiveRidgeANC as Core
    else:
        from agi_ai.anc_scalable import ScalableANC as Core
    kwargs = {"width": 32, "layers": 2, "group_dim": 8,
                  "memory_dim": 0 if family == "scalable" else 8}
    return Core(**kwargs), {"family": family, "kwargs": kwargs}


def logits(model, inputs):
    output = model(inputs)
    return output[0] if isinstance(output, tuple) else output


def byte_core(name):
    if name in BYTE_FACTORIES:
        return BYTE_FACTORIES[name]()
    return build_model(name)[0]
