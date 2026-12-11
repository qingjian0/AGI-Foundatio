from __future__ import annotations

import torch
import torch.nn.functional as F
import pytest

from agi_ai.foundation import FoundationModel
from agi_ai.foundation_memory import FoundationMemoryModel
from scripts.train_task_model import _encode, example_loss


@pytest.mark.parametrize("candidate", ["a", "b"])
def test_teacher_forced_and_incremental_logits_match_at_every_target_byte(candidate: str) -> None:
    torch.manual_seed(101 if candidate == "a" else 103)
    model = FoundationModel() if candidate == "a" else FoundationMemoryModel()
    model.eval()
    device = torch.device("cpu")
    prompt = "<QUERY> key <ANSWER>"
    target = "AΩ\n"

    prompt_ids = _encode(prompt, device)
    target_ids = _encode(target, device)
    teacher_inputs = torch.cat((prompt_ids, target_ids[:-1])).unsqueeze(0)

    with torch.no_grad():
        teacher_result = model(teacher_inputs)
        teacher_logits = teacher_result[0][
            :, prompt_ids.numel() - 1 : prompt_ids.numel() + target_ids.numel() - 1, :
        ]
        expected_state = teacher_result[1]
        expected_memory = teacher_result[2] if len(teacher_result) == 3 else None

        incremental_result = model(prompt_ids.unsqueeze(0))
        step_logits = incremental_result[0][:, -1, :]
        state = incremental_result[1]
        memory = incremental_result[2] if len(incremental_result) == 3 else None

        first_argmax_divergence = None
        for position, target_byte in enumerate(target_ids):
            teacher_step = teacher_logits[:, position, :]
            if not torch.equal(step_logits.argmax(dim=-1), teacher_step.argmax(dim=-1)):
                first_argmax_divergence = position
            torch.testing.assert_close(
                step_logits,
                teacher_step,
                rtol=1e-5,
                atol=1e-6,
                msg=lambda message: (
                    f"candidate={candidate}, target_position={position}, "
                    f"first_argmax_divergence={first_argmax_divergence}: {message}"
                ),
            )
            if position + 1 < target_ids.numel():
                next_input = target_byte.reshape(1, 1)
                if memory is None:
                    next_result = model(next_input, state=state)
                else:
                    next_result = model(next_input, state=state, memory=memory)
                step_logits = next_result[0][:, -1, :]
                state = next_result[1]
                memory = next_result[2] if len(next_result) == 3 else None

        torch.testing.assert_close(state, expected_state, rtol=1e-5, atol=1e-6)
        if expected_memory is not None:
            assert memory is not None
            torch.testing.assert_close(memory, expected_memory, rtol=1e-5, atol=1e-6)

        expected_loss = F.cross_entropy(teacher_logits.squeeze(0), target_ids)
        actual_loss = example_loss(model, type("Example", (), {
            "prompt": prompt,
            "target": target[:-1],
        })(), device)
        torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-5, atol=1e-6)
