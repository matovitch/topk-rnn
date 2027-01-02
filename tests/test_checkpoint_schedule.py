import threading
from pathlib import Path

import pytest
import torch

from topk_rnn.checkpoint_schedule import CheckpointConfig, CheckpointUploader, repo_path, scheduled_steps
from topk_rnn.config import Config
from topk_rnn.inspect import load_model
from topk_rnn.model import TopKRNN
from topk_rnn.train import build_optimizer


def test_scheduled_steps() -> None:
    assert scheduled_steps(1000, 2, 10000) == [1000, 2000, 4000, 8000]
    assert scheduled_steps(1000, 2, 999) == []
    assert scheduled_steps(500, 1.5, 2000) == [500, 750, 1125, 1688]
    with pytest.raises(ValueError):
        CheckpointConfig(True, "repo", 1000, 1.0, "")
    assert repo_path("run-a", 2000) == "runs/run-a/step_002000.pt"


def test_uploader_saves_schedule_and_final(tiny_config: Config, tmp_path: Path) -> None:
    cfg = tiny_config
    model = TopKRNN(cfg.model)
    optimizer = build_optimizer(model, cfg)
    uploads: list[tuple[str, int]] = []
    threads: set[int] = set()

    def fake_upload(path: Path, path_in_repo: str) -> None:
        threads.add(threading.get_ident())
        uploads.append((path_in_repo, threading.get_ident()))

    uploader = CheckpointUploader(
        CheckpointConfig(True, "repo", 2, 2.0, ""), "smoke", tmp_path, None, upload=fake_upload
    )
    saved = [step for step in range(1, 8) if uploader.maybe_save(step, model, optimizer, cfg)]
    uploader.finish(7, model, optimizer, cfg)
    assert saved == [2, 4]
    assert sorted(name for name, _ in uploads) == [
        "runs/smoke/step_000002.pt",
        "runs/smoke/step_000004.pt",
        "runs/smoke/step_000007.pt",
    ]
    assert all(ident != threading.get_ident() for _, ident in uploads)
    loaded, meta = load_model(tmp_path / "smoke" / "step_000004.pt")
    assert meta["step"] == 4
    for a, b in zip(model.parameters(), loaded.parameters(), strict=True):
        assert torch.equal(a.detach().cpu(), b)


def test_upload_failure_does_not_raise(tiny_config: Config, tmp_path: Path) -> None:
    cfg = tiny_config
    model = TopKRNN(cfg.model)

    def failing(path: Path, path_in_repo: str) -> None:
        raise OSError("offline")

    uploader = CheckpointUploader(
        CheckpointConfig(True, "repo", 1, 2.0, "run"), "smoke", tmp_path, None, upload=failing
    )
    uploader.maybe_save(1, model, build_optimizer(model, cfg), cfg)
    uploader.wait()
    assert len(uploader.errors) == 1
