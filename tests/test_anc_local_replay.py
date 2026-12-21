"""End-to-end CPU replay contract for the local corpus trainer."""
import sys

import pytest

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("architecture,backend", [("base", "autograd"), ("integral", "autograd"), ("affine", "autograd"), ("stable", "autograd"), ("scalable", "autograd"), ("scalable", "serial-adjoint")])
def test_local_training_resume(tmp_path, monkeypatch, architecture, backend):
    from scripts.train_anc_local import main

    corpus = tmp_path / "corpus.txt"
    corpus.write_bytes(b"the bird visits the nest.\n" * 64)
    full = tmp_path / "full.pt"
    split = tmp_path / "split.pt"

    def run(path, steps, resume=False):
        args = ["train_anc_local", "--text", str(corpus), "--checkpoint", str(path),
                "--steps", str(steps), "--length", "8", "--batch", "2",
                "--checkpoint-every", "1", "--architecture", architecture,
                "--backend", backend, "--width", "32", "--layers", "2"]
        if resume:
            args.append("--resume")
        monkeypatch.setattr(sys, "argv", args)
        main()

    run(full, 4)
    run(split, 2)
    run(split, 2, True)
    a = torch.load(full, weights_only=True)
    b = torch.load(split, weights_only=True)
    assert a["step"] == b["step"] == 4

    def compare(x, y):
        if isinstance(x, torch.Tensor):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        elif isinstance(x, dict):
            assert x.keys() == y.keys()
            for k in x:
                compare(x[k], y[k])
        elif isinstance(x, (list, tuple)):
            assert len(x) == len(y)
            for u, v in zip(x, y):
                compare(u, v)
        else:
            assert x == y

    compare(a, b)
