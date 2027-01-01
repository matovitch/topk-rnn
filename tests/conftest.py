from dataclasses import replace
from pathlib import Path

import pytest
import torch

from topk_rnn.config import Config, load_config
from topk_rnn.train import smoke_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def tiny_config(tmp_path: Path) -> Config:
    torch.manual_seed(0)
    cfg = smoke_config(load_config(ROOT / "configs/default.toml"))
    return replace(cfg, run=replace(cfg.run, output_dir=str(tmp_path)))
