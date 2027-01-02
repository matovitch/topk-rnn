"""Exponentially spaced checkpoint uploads to the Hugging Face model repo, done in a background thread.

Checkpoints are written at steps ``first_step``, ``first_step * factor``, ``first_step * factor**2``, ... and once
more when ``finish`` is called. They are stored as ``runs/<run_id>/step_<step:06d>.pt`` in the repo.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from topk_rnn.runtime import checkpoint
from topk_rnn.runtime.config import to_dict


@dataclass(frozen=True)
class CheckpointConfig:
    enabled: bool
    repo_id: str
    first_step: int
    factor: float
    run_id: str  # empty: the run name from [run]

    def __post_init__(self) -> None:
        if self.first_step < 1:
            raise ValueError("checkpoint.first_step must be >= 1")
        if self.factor <= 1:
            raise ValueError("checkpoint.factor must be > 1")


def scheduled_steps(first_step: int, factor: float, last_step: int) -> list[int]:
    """Steps first_step * factor**i that are <= last_step."""
    steps: list[int] = []
    i = 0
    while True:
        step = round(first_step * factor**i)
        if step > last_step:
            return steps
        if not steps or step > steps[-1]:
            steps.append(step)
        i += 1


def repo_path(run_id: str, step: int) -> str:
    return f"runs/{run_id}/step_{step:06d}.pt"


def snapshot(model: nn.Module, optimizer: torch.optim.Optimizer, config: Any, step: int) -> dict[str, Any]:
    """Copy the model and optimizer state to CPU so the upload thread sees a fixed version."""

    def to_cpu(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return value.detach().to("cpu", copy=True)
        if isinstance(value, dict):
            return {k: to_cpu(v) for k, v in value.items()}
        if isinstance(value, list):
            return [to_cpu(v) for v in value]
        return value

    return {
        "model": to_cpu(model.state_dict()),
        "optimizer": to_cpu(optimizer.state_dict()),
        "config": to_dict(config),
        "step": step,
    }


class CheckpointUploader:
    """Save scheduled checkpoints locally and upload them without blocking the training loop."""

    def __init__(
        self,
        cfg: CheckpointConfig,
        run_id: str,
        output_dir: str | Path,
        token: str | None,
        upload: Callable[[Path, str], None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.run_id = cfg.run_id or run_id
        self.dir = Path(output_dir) / self.run_id
        self.token = token
        self.upload = upload or self._upload_to_hub
        self.done: set[int] = set()
        self.errors: list[str] = []
        self.uploaded: list[str] = []
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint-upload")
        self._lock = threading.Lock()
        self._futures: list[Future] = []

    def _upload_to_hub(self, path: Path, path_in_repo: str) -> None:
        from huggingface_hub import HfApi

        HfApi(token=self.token).upload_file(
            path_or_fileobj=path,
            path_in_repo=path_in_repo,
            repo_id=self.cfg.repo_id,
            repo_type="model",
            commit_message=f"Checkpoint {path_in_repo}",
        )

    def _save_and_upload(self, payload: dict[str, Any], step: int) -> None:
        try:
            path = checkpoint.save(payload, self.dir / f"step_{step:06d}.pt")
            target = repo_path(self.run_id, step)
            self.upload(path, target)
            with self._lock:
                self.uploaded.append(target)
            print(f"Uploaded checkpoint {target}", flush=True)
        except Exception as exc:  # never break training because of an upload
            with self._lock:
                self.errors.append(f"step {step}: {type(exc).__name__}: {exc}")
            print(f"Checkpoint upload failed at step {step} ({type(exc).__name__})", flush=True)

    def _submit(self, model: nn.Module, optimizer: torch.optim.Optimizer, config: Any, step: int) -> None:
        self.done.add(step)
        payload = snapshot(model, optimizer, config, step)
        self._futures.append(self._pool.submit(self._save_and_upload, payload, step))

    def maybe_save(self, step: int, model: nn.Module, optimizer: torch.optim.Optimizer, config: Any) -> bool:
        """Call after each training step. Queues an upload if `step` is on the exponential schedule."""
        if not self.cfg.enabled or step in self.done or step < self.cfg.first_step:
            return False
        if step not in scheduled_steps(self.cfg.first_step, self.cfg.factor, step):
            return False
        self._submit(model, optimizer, config, step)
        return True

    def finish(self, step: int, model: nn.Module, optimizer: torch.optim.Optimizer, config: Any) -> None:
        """Queue the final checkpoint (unless already saved at this step) and wait for all uploads."""
        if self.cfg.enabled and step not in self.done:
            self._submit(model, optimizer, config, step)
        self.wait()

    def wait(self) -> None:
        for future in self._futures:
            future.result()
