"""End-to-end parameter-matched fact-slot fusion for HIE language models.

F1 performs learned slot localization and injects a soft value representation into
the language model at the answer marker. F2 shares that path and additionally
supports exact copying from the model-selected source span at inference time.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

from agi_ai.architecture_modules import CompiledCandidateModel
from agi_ai.fact_slot_retriever import FactSlotRetriever, copy_value_span


@dataclass(frozen=True)
class ParsedRetrievalPrompt:
    """Canonical prompt metadata with all offsets measured in source UTF-8 bytes."""

    source: bytes
    fact_keys: tuple[str, ...]
    query_key: str
    value_spans: tuple[tuple[int, int], ...]
    value_token_ids: tuple[tuple[int, ...], ...]
    answer_position: int


def parse_canonical_retrieval_prompt(
    prompt: str | bytes, context_length: int | None = None
) -> ParsedRetrievalPrompt:
    """Parse canonical or alternate fact/query serialization into byte offsets."""
    source = prompt.encode("utf-8") if isinstance(prompt, str) else bytes(prompt)
    if context_length is not None and len(source) > context_length:
        raise ValueError("prompt exceeds the configured context length")

    answer_position = len(source) - 3
    if source.startswith(b"F:") and source.endswith(b" <A>"):
        fact_start = 2
        query_separator = source.rfind(b";Q=", fact_start, len(source) - 4)
        if query_separator < 0:
            raise ValueError("prompt is missing the ;Q= query separator")
        fact_end = query_separator
        query_start = query_separator + 3
        query_end = len(source) - 4
    elif source.startswith(b"FACTS[") and source.endswith(b"] <A>"):
        fact_start = len(b"FACTS[")
        query_separator = source.find(b"] QUERY[", fact_start, len(source) - 5)
        if query_separator < 0:
            raise ValueError("alternate prompt is missing the ] QUERY[ separator")
        fact_end = query_separator
        query_start = query_separator + len(b"] QUERY[")
        query_end = len(source) - 5
    else:
        raise ValueError("prompt must use canonical or alternate retrieval format")

    query_bytes = source[query_start:query_end]
    if not query_bytes:
        raise ValueError("query key must not be empty")

    facts_bytes = source[fact_start:fact_end]
    if not facts_bytes:
        raise ValueError("prompt must contain at least one fact")
    if facts_bytes.endswith(b";"):
        raise ValueError("fact slots must be non-empty")
    fact_keys: list[str] = []
    value_spans: list[tuple[int, int]] = []
    value_token_ids: list[tuple[int, ...]] = []
    seen_keys: set[bytes] = set()
    cursor = fact_start
    while cursor < fact_end:
        separator = source.find(b";", cursor, fact_end)
        segment_end = fact_end if separator < 0 else separator
        segment = source[cursor:segment_end]
        equals = segment.find(b"=")
        if equals <= 0 or equals == len(segment) - 1:
            raise ValueError("each fact must contain a non-empty key and value")
        key_bytes = segment[:equals]
        value_bytes = segment[equals + 1:]
        if key_bytes in seen_keys:
            raise ValueError("fact keys must be unique")
        seen_keys.add(key_bytes)
        try:
            fact_keys.append(key_bytes.decode("utf-8"))
        except UnicodeDecodeError as error:
            raise ValueError("fact keys must be valid UTF-8") from error
        value_spans.append((cursor + equals + 1, segment_end))
        value_token_ids.append(tuple(value_bytes))
        cursor = segment_end + 1

    try:
        query_key = query_bytes.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("query key must be valid UTF-8") from error
    return ParsedRetrievalPrompt(
        source=source,
        fact_keys=tuple(fact_keys),
        query_key=query_key,
        value_spans=tuple(value_spans),
        value_token_ids=tuple(value_token_ids),
        answer_position=answer_position,
    )

def collate_canonical_retrieval_prompts(
    prompts: Sequence[str | bytes], pad_to: int | None = None
) -> dict[str, object]:
    """Build byte IDs and non-target metadata for canonical or alternate prompts."""
    if not prompts:
        raise ValueError("at least one prompt is required")
    parsed = [parse_canonical_retrieval_prompt(prompt) for prompt in prompts]
    width = max(len(item.source) for item in parsed) if pad_to is None else pad_to
    if width < max(len(item.source) for item in parsed):
        raise ValueError("pad_to is shorter than at least one prompt")
    input_ids = torch.zeros((len(parsed), width), dtype=torch.long)
    for row, item in enumerate(parsed):
        input_ids[row, : len(item.source)] = torch.tensor(list(item.source), dtype=torch.long)
    return {
        "input_ids": input_ids,
        "query_keys": [item.query_key for item in parsed],
        "fact_keys": [list(item.fact_keys) for item in parsed],
        "value_token_ids": [
            [list(value) for value in item.value_token_ids] for item in parsed
        ],
        "answer_positions": [item.answer_position for item in parsed],
        "sources": [item.source for item in parsed],
        "value_spans": [list(item.value_spans) for item in parsed],
    }


class FactSlotFusionModel(nn.Module):
    """HIE language model plus a learned fact-slot retriever, with no added adapter."""

    def __init__(
        self, language_model: CompiledCandidateModel, variant: str = "F1"
    ) -> None:
        super().__init__()
        if variant not in {"F1", "F2"}:
            raise ValueError("variant must be F1 or F2")
        if language_model.family != "hierarchical_memory":
            raise ValueError("fact-slot fusion currently requires a hierarchical-memory model")
        self.language_model = language_model
        self.retriever = FactSlotRetriever(embedding_dim=32, hidden_dim=32)
        self.variant = variant

    def _encode_value_slots(
        self, value_token_ids: Sequence[Sequence[Sequence[int]]], device: torch.device
    ) -> Tensor:
        rows: list[Tensor] = []
        for values in value_token_ids:
            if not values:
                raise ValueError("every example must include at least one fact value")
            vectors = []
            for value in values:
                if not value:
                    raise ValueError("fact values must not be empty")
                if any(int(token) < 0 or int(token) > 255 for token in value):
                    raise ValueError("fact value token IDs must be UTF-8 byte values 0..255")
                ids = torch.tensor(list(value), dtype=torch.long, device=device)
                vectors.append(self.language_model.embedding(ids).mean(dim=0))
            rows.append(torch.stack(vectors, dim=0))
        return pad_sequence(rows, batch_first=True, padding_value=0.0)

    def forward(
        self,
        input_ids: Tensor,
        *,
        query_keys: Sequence[str],
        fact_keys: Sequence[Sequence[str]],
        value_token_ids: Sequence[Sequence[Sequence[int]]],
        answer_positions: Sequence[int] | Tensor,
    ) -> dict[str, Tensor]:
        """Return LM logits and learned slot/unknown outputs for one aligned batch."""
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        batch_size, sequence_length = input_ids.shape
        if sequence_length > self.language_model.context_length:
            raise ValueError("input sequence exceeds the language model context length")
        if not (
            len(query_keys) == len(fact_keys) == len(value_token_ids) == batch_size
        ):
            raise ValueError("query, fact, and value metadata must align with input batch")
        if any(
            len(keys) != len(values)
            for keys, values in zip(fact_keys, value_token_ids, strict=True)
        ):
            raise ValueError("fact keys and fact values must have the same slot count per row")

        positions = torch.as_tensor(
            answer_positions, dtype=torch.long, device=input_ids.device
        )
        if positions.shape != (batch_size,):
            raise ValueError("answer_positions must contain one position per example")
        if bool((positions < 0).any()) or bool((positions >= sequence_length).any()):
            raise ValueError("answer position is outside the input sequence")

        source_rows = input_ids.detach().to("cpu").tolist()
        position_values = positions.detach().cpu().tolist()
        for row, answer_position in enumerate(position_values):
            source_end = int(answer_position) + 3
            if source_end > sequence_length:
                raise ValueError("answer marker extends beyond the input sequence")
            byte_values = source_rows[row][:source_end]
            if any(int(token) < 0 or int(token) > 255 for token in byte_values):
                raise ValueError("input prompt IDs must be byte values in 0..255")
            parsed = parse_canonical_retrieval_prompt(
                bytes(int(token) for token in byte_values),
                context_length=self.language_model.context_length,
            )
            if parsed.answer_position != int(answer_position):
                raise ValueError("answer_positions do not match the canonical input prompt")
            if parsed.query_key != query_keys[row]:
                raise ValueError("query_keys do not match the canonical input prompt")
            if parsed.fact_keys != tuple(fact_keys[row]):
                raise ValueError("fact_keys do not match the canonical input prompt")
            supplied_values = tuple(
                tuple(int(token) for token in value)
                for value in value_token_ids[row]
            )
            if parsed.value_token_ids != supplied_values:
                raise ValueError("value_token_ids do not match the canonical input prompt")

        slot_logits, route_logits, raw_scores = self.retriever(
            list(query_keys), [list(keys) for keys in fact_keys], device=input_ids.device
        )
        value_vectors = self._encode_value_slots(value_token_ids, input_ids.device)
        if value_vectors.shape[:2] != slot_logits.shape:
            raise AssertionError("encoded value slots do not align with retriever slot logits")

        slot_weights = torch.softmax(slot_logits, dim=-1)
        retrieved_value = torch.sum(value_vectors * slot_weights.unsqueeze(-1), dim=1)
        injection_positions = positions + 2
        marker_mask = F.one_hot(
            injection_positions, num_classes=sequence_length
        ).to(retrieved_value.dtype)
        input_additions = marker_mask.unsqueeze(-1) * retrieved_value.unsqueeze(1)
        hidden = self.language_model.forward_hidden(
            input_ids, input_embedding_additions=input_additions
        )
        logits = self.language_model.output_projection(
            self.language_model.output_norm(hidden)
        )
        return {
            "logits": logits,
            "slot_logits": slot_logits,
            "route_logits": route_logits,
            "raw_scores": raw_scores,
            "retrieved_value": retrieved_value,
        }


    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        *,
        query_keys: Sequence[str],
        fact_keys: Sequence[Sequence[str]],
        value_token_ids: Sequence[Sequence[Sequence[int]]],
        answer_positions: Sequence[int] | Tensor,
        max_new_bytes: int = 32,
        answerable_threshold: float = 0.5,
        unknown_bytes: bytes | None = None,
        include_slot_pointer: bool = False,
    ) -> list[bytes]:
        """Return answer bytes: F1 decodes autoregressively; F2 copies the chosen span.

        F2 returns the complete selected value span, independent of max_new_bytes.
        With include_slot_pointer=True, F2 emits the shared benchmark contract
        P{slot_index:02X}V{raw_utf8_value}; unknown routes emit b"UNKNOWN" by default.
        """
        if max_new_bytes < 0:
            raise ValueError("max_new_bytes must be non-negative")
        if unknown_bytes is not None and not isinstance(unknown_bytes, bytes):
            raise TypeError("unknown_bytes must be bytes or None")
        abstention_bytes = (
            (b"UNKNOWN" if include_slot_pointer else b"")
            if unknown_bytes is None else unknown_bytes
        )
        batch_size = input_ids.shape[0]
        if input_ids.ndim != 2 or not (
            len(query_keys) == len(fact_keys) == len(value_token_ids) == batch_size
        ):
            raise ValueError("generation inputs and metadata must align by batch row")
        positions = torch.as_tensor(
            answer_positions, dtype=torch.long, device=input_ids.device
        )
        if positions.shape != (batch_size,):
            raise ValueError("answer_positions must contain one position per example")

        generated: list[bytes] = []
        for row in range(batch_size):
            answer_position = int(positions[row].item())
            source_end = answer_position + 3
            if answer_position < 0 or source_end > input_ids.shape[1]:
                raise ValueError("answer marker is outside the source prompt")
            prompt_ids = input_ids[row : row + 1, :source_end]
            byte_values = prompt_ids.detach().to("cpu").tolist()[0]
            if any(int(token) < 0 or int(token) > 255 for token in byte_values):
                raise ValueError("input prompt IDs must be byte values in 0..255")
            source = bytes(int(token) for token in byte_values)
            parsed = parse_canonical_retrieval_prompt(
                source, context_length=self.language_model.context_length
            )
            row_query = [query_keys[row]]
            row_facts = [fact_keys[row]]
            row_values = [value_token_ids[row]]
            row_positions = [answer_position]

            outputs = self(
                prompt_ids,
                query_keys=row_query,
                fact_keys=row_facts,
                value_token_ids=row_values,
                answer_positions=row_positions,
            )
            actions = self.inference_actions(
                outputs,
                sources=[source],
                value_spans=[parsed.value_spans],
                answerable_threshold=answerable_threshold,
            )
            if not actions[0]["answerable"]:
                generated.append(abstention_bytes)
                continue
            if self.variant == "F2":
                copied = actions[0]["copied_bytes"]
                if not isinstance(copied, bytes):
                    raise AssertionError("F2 answerable route must return copied bytes")
                if include_slot_pointer:
                    slot_index = int(actions[0]["slot_index"])
                    generated.append(
                        b"P" + f"{slot_index:02X}".encode("ascii") + b"V" + copied
                    )
                else:
                    generated.append(copied)
                continue

            current_ids = prompt_ids
            generated_ids: list[int] = []
            for step in range(max_new_bytes):
                if current_ids.shape[1] >= self.language_model.context_length:
                    break
                step_outputs = outputs if step == 0 else self(
                    current_ids,
                    query_keys=row_query,
                    fact_keys=row_facts,
                    value_token_ids=row_values,
                    answer_positions=row_positions,
                )
                next_token = step_outputs["logits"][0, -1].argmax(dim=-1)
                token_id = int(next_token.item())
                if token_id == 10:  # LF is the shared autoregressive end-of-answer token.
                    break
                generated_ids.append(token_id)
                current_ids = torch.cat(
                    (current_ids, next_token.view(1, 1)), dim=1
                )
            generated.append(bytes(generated_ids))
        return generated

    @staticmethod
    def compute_loss(
        outputs: dict[str, Tensor],
        lm_labels: Tensor,
        slot_targets: Tensor,
        answerable_targets: Tensor,
        *,
        lambda_lm: float = 1.0,
        lambda_slot: float = 0.5,
        lambda_unknown: float = 0.25,
        ignore_index: int = -100,
    ) -> dict[str, Tensor]:
        """Compute causal-LM, answerable-slot, and answerable/unknown objectives.

        answerable_targets uses 1 for answerable and 0 for unknown. Unknown rows
        use slot target -1 and are excluded from slot cross-entropy.
        """
        logits = outputs["logits"]
        route_logits = outputs["route_logits"]
        slot_logits = outputs["slot_logits"]
        if lm_labels.shape != logits.shape[:2]:
            raise ValueError("lm_labels must match [batch, sequence] logits dimensions")
        if slot_targets.shape != route_logits.shape or answerable_targets.shape != route_logits.shape:
            raise ValueError("slot and answerability targets must contain one value per row")
        if not bool(((answerable_targets == 0) | (answerable_targets == 1)).all()):
            raise ValueError("answerable_targets must contain only 0 or 1")

        shifted_logits = logits[:, :-1, :].contiguous()
        shifted_labels = lm_labels[:, 1:].contiguous()
        valid_lm = shifted_labels != ignore_index
        if bool(valid_lm.any()):
            lm_loss = F.cross_entropy(shifted_logits[valid_lm], shifted_labels[valid_lm])
        else:
            lm_loss = logits.sum() * 0.0

        answerable_mask = answerable_targets.bool()
        if bool(answerable_mask.any()):
            if bool((slot_targets[answerable_mask] < 0).any()):
                raise ValueError("answerable examples require a valid slot target")
            slot_loss = F.cross_entropy(
                slot_logits[answerable_mask], slot_targets[answerable_mask].long()
            )
        else:
            slot_loss = slot_logits.sum() * 0.0

        unknown_loss = F.binary_cross_entropy_with_logits(
            route_logits, answerable_targets.to(route_logits.dtype)
        )
        total = lambda_lm * lm_loss + lambda_slot * slot_loss + lambda_unknown * unknown_loss
        return {
            "loss": total,
            "lm_loss": lm_loss,
            "slot_loss": slot_loss,
            "unknown_loss": unknown_loss,
        }

    @torch.no_grad()
    def inference_actions(
        self,
        outputs: dict[str, Tensor],
        *,
        sources: Sequence[bytes],
        value_spans: Sequence[Sequence[tuple[int, int]]],
        answerable_threshold: float = 0.5,
    ) -> list[dict[str, object]]:
        """Select slots from model logits; F2 optionally copies the selected value bytes."""
        if not 0.0 <= answerable_threshold <= 1.0:
            raise ValueError("answerable_threshold must be between 0 and 1")
        batch_size = outputs["route_logits"].shape[0]
        if len(sources) != batch_size or len(value_spans) != batch_size:
            raise ValueError("source bytes and value spans must align with model batch")
        route_probabilities = torch.sigmoid(outputs["route_logits"]).detach().cpu().tolist()
        slot_indices = outputs["slot_logits"].argmax(dim=-1).detach().cpu().tolist()
        actions: list[dict[str, object]] = []
        for row in range(batch_size):
            answerable = route_probabilities[row] >= answerable_threshold
            slot_index = int(slot_indices[row]) if answerable else -1
            if slot_index >= len(value_spans[row]):
                raise ValueError("model selected a padded or missing fact slot")
            copied = (
                copy_value_span(sources[row], value_spans[row], slot_index)
                if self.variant == "F2" and answerable
                else None
            )
            actions.append({
                "answerable": answerable,
                "answerable_probability": float(route_probabilities[row]),
                "slot_index": slot_index,
                "copied_bytes": copied,
            })
        return actions


def build_fusion_batch(
    prompts: Sequence[str | bytes], pad_to: int | None = None
) -> dict[str, object]:
    """Alias retained for concise training/evaluation call sites."""
    return collate_canonical_retrieval_prompts(prompts, pad_to=pad_to)
