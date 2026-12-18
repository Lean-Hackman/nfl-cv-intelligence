import tempfile
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


def test_online_resume():
    from nflcv.live.app import main
    from nflcv.live.session import replay

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        path = root / "model.pt"
        previous = None
        for i in range(2):
            log = root / f"{i}.jsonl"
            args = [
                "--demo",
                "--duration",
                "1.2",
                "--no-dashboard",
                "--learn",
                str(path),
                "--output",
                str(log),
            ]
            if i:
                args.append("--resume-learning")
            assert main(args) == 0
            saved = torch.load(path, map_location="cpu", weights_only=True)
            assert saved["steps"] == replay(log)["state"]["metrics"]["training_steps"]
            assert saved["steps"] >= 1
            if i:
                assert saved["steps"] > previous["steps"]
                assert not torch.equal(
                    previous["model"]["0.weight"], saved["model"]["0.weight"]
                )
            previous = saved
        assert len(list(root.iterdir())) == 3
