import pytest

torch = pytest.importorskip("torch")


def test_profile_device_checks_run_before_loading_plan(monkeypatch, tmp_path):
    from scripts.profile_agi_100m_family_optimizer_step import profile_optimizer_step

    args = {"sequence_length": 2048, "threads": 1, "plan_path": tmp_path / "absent.json"}
    with pytest.raises(ValueError, match="device"):
        profile_optimizer_step("test", device="invalid", **args)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA requested"):
        profile_optimizer_step("test", device="cuda", **args)
