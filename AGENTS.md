# Agent Instructions (`topk-rnn`)

## Architecture & authority

- Design and terminology: [`docs/DESIGN.md`](docs/DESIGN.md). The original idea note is [`docs/notes/topk-rnn-idea.md`](docs/notes/topk-rnn-idea.md).
- Default config: `configs/default.toml`. **Never guess config keys — inspect that file or `topk_rnn.config` directly.**
- The model is signal agnostic: MLPs only. The recurrent state is dense; top-k truncations are side branches used only for the next-tile loss (each with its own restorer before the shared decoder; lossless bypasses them). There is no reconstruction loss and no reversible design.
- RMS normalization and hard top-k by absolute value run in fp32.

## Code conventions

- Use pixi for environments and tasks. Keep hyperparameters, timings and other tunable values in TOML configs rather than hard-coding them.
- Keep modules small and separate; add new features in new modules that fit the existing architecture.
- Start minimal; add features when needed.
- When removing or changing an option, remove it completely; do not keep backward-compatibility shims.
- Keep attribution comments in code ported from lpap_v3.
- Never print or log secrets. Local secrets go in gitignored `secrets.toml`.

## molab operational rules (strict — account ban risk)

- Run training only in foreground notebook cells. Never launch background scripts, daemons or detached processes on molab.
- Put datasets, checkpoints, logs and caches in `/tmp/topk-rnn`, never in the persistent `/marimo` workspace.
- Keep runs well under the 12h session limit (≤ 6h per batch), take a break between long batches, start a fresh session per long batch, and never auto-chain long batches.

## Local verification

``bash
pixi run format
pixi run lint
pixi run test
```

Add `-e cpu` to use the CPU environment, e.g. `pixi run -e cpu test`. The CPU host has limited RAM; keep local tests small.
