# Design: Top-k RNN

Status: early scaffold, not trained. This document describes the planned experiment. The original discussion note is kept in [notes/topk-rnn-idea.md](notes/topk-rnn-idea.md).

## Goal

lpap showed how strong the top-k autoencoder approach is. Here we want to find out whether a top-k-shaped latent space is a good **working memory** for a recurrent model, not just a good compression code. The model reads a sequence of signal chunks one after another and predicts the next chunk. As a side result, we measure how prediction quality degrades when only k coordinates of the state are kept.

## Data

- Storage and loading: `scripts/prepare_imagenet64_gray.py` writes sharded uint8 `.npy` arrays and a manifest; `src/topk_rnn/imagenet.py` downloads the private copy from Hugging Face and memory-maps the arrays. Training samples uniformly with replacement from the training split.
- Full downsampled ImageNet 64×64 from the start: [benjamin-paine/imagenet-1k-64x64](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-64x64). About 1.28M training images and about 1.9 GB of compressed parquet. As grayscale uint8, the training set is about 1.28M × 4096 B ≈ 5.2 GB.
- Convert to grayscale and preprocess once into a compact array format. Scale pixels to [0, 1].
- No data augmentation for now: the dataset is diverse and every prefix is trained.
- Read each 64×64 image along **one continuous 64×64 Hilbert curve** and cut it into 16 consecutive chunks of 256 pixels.
- Each chunk is one 16×16 tile, flattened in curve order into a 256-dimensional vector. Each image becomes a sequence x₁ … x₁₆. The mapping is implemented, with its inverse, in `src/topk_rnn/hilbert.py`.
- Because the curve is continuous, the last pixel of a tile and the first pixel of the next tile are neighbors in the image. Each chunk is traversed with the rotation or reflection that keeps the curve continuous, so tiles do not all share one orientation.

The architecture is **signal agnostic**: MLPs only, no convolutions, and no image or 2D prior. The model only sees 256-dimensional vectors. For an MLP, the Hilbert order inside a tile is just a storage convention (any fixed order is equivalent up to a permutation of the weights). The Hilbert order between tiles matters because it determines which neighbors the RNN has already seen.

## Model

The recurrent state sₜ ∈ ℝᵈ is **dense with a fixed dimension d = 1024**, independent of k. The initial state s₀ is zero.

At each step t = 1 … 15, an update MLP takes only the current tile xₜ and the previous state sₜ₋₁, and produces two d-dimensional vectors:

- an **eraser** eₜ ∈ [0, 1]ᵈ, from a sigmoid, with bias initialized so eₜ starts around 0.1–0.2 (0.15 in the default config);
- a **writing vector** vₜ, unbounded (no tanh).

$$ s_t = (1 - e_t) \odot s_{t-1} + v_t $$

Erasing and writing are decoupled, as with LSTM forget and input gates: the model can write without erasing, and erase without writing. This replaces the earlier convex blend.

- The update network and decoder use Pre-Norm ResMLP blocks (LayerNorm → Linear → GELU → Linear, residual).
- The recurrence carries the raw state. Before the top-k branches and the decoder, the state is divided by its RMS, one scalar per sample: ŝₜ = sₜ / RMS(sₜ). This replaces the scale control that lpap_v3 got from its volume-preserving reversible transform. A per-sample scalar does not change which coordinates top-k selects. Add a bound on vₜ only if training is unstable.
- Because eₜ and vₜ depend on sₜ₋₁, this is a true gated RNN. Training uses **full backpropagation through time**; with at most 15 steps there is no need for truncation. No parallel scan.
- A decoder reads a state and predicts the next tile x̂ₜ₊₁.

### Top-k side branches

Top-k keeps the k coordinates with the largest absolute value and sets the others to zero. Selection is exact and computed in fp32; gradients flow through the kept coordinates only.

At each step the decoder receives four versions of ŝₜ: top-k for **k = 128, 256, 512**, plus the full normalized state ("**lossless**"). The truncated versions are side branches only. The recurrence always carries the full dense state.

As in lpap_v3, each top-k branch has its own **restorer** (`src/topk_rnn/restorers.py`): a tapered Pre-Norm ResMLP with identity skip, applied to the truncated normalized state before the shared decoder. Smaller k gets more blocks: **3 blocks for k=128, 2 for k=256, 1 for k=512**, configurable with `model.restorer_blocks`. The last projection of every block is zero-initialized, so each restorer starts as the exact identity. The lossless branch and inference (`predict_next`) go straight to the shared decoder.

- lossy branch: `sₜ → RMS norm → top-k → restorer_k → shared decoder`
- lossless branch: `sₜ → RMS norm → shared decoder`

Top-k is only a bottleneck used to shape the latent space: it pushes the most useful information into the largest coordinates. It does not define the dimension of sₜ.

### No reversible design

The lpap trick of an exactly invertible lossless branch does not apply: the next tile is not determined by the past, and the tile (256) and state (1024) sizes differ. The lossless loss is not expected to reach 0. It measures how predictable the next tile is, and the gap between each k and lossless measures what each truncation costs.

## Training

- Joint, end-to-end training of the update network, recurrence, restorers and decoder.
- Loss: pixel L2 (mean squared error) between the prediction and the next tile, for each branch. The four branch losses are summed in parallel, as in lpap_v2. There is no reconstruction loss; this is not an autoencoder.
- Every prefix counts: a prefix of length t predicts tile t+1, for t = 1 … 15. Tile 16 is the longest prefix and the main evaluation, scored with PSNR.
- Following the original note, each example samples one prefix length, **uniformly** from 1 to 15 (`train.prefix_mode = "sampled"`). The scaffold also supports `"all"`, which averages the loss over all 15 prefixes of every example.
- `train.loss_tail` (default 0) can restrict the loss to a tail of those prefixes. With `loss_tail = 4`, `"all"` averages only the last 4 predictions (tiles 13–16) and `"sampled"` draws prefix lengths only from that tail. The unroll still reads every tile, with full BPTT. 0 or an absent key means every prefix.
- If uniform sampling struggles, try a curriculum that shifts the distribution from short to long prefixes during training. This is not implemented yet.
- Inference: read tiles 1–15 without truncation and decode s₁₅ to predict tile 16.

## Monitoring

Log, for every branch, the loss and its gap to lossless, plus the **dead-latent share**: the fraction of coordinates that never enter the top-128 or top-512 over a batch. Some coordinates being selected much more often than others is expected and acceptable. Act only if many coordinates are never used. The lossless branch already gives gradient to all coordinates.

## Baselines

Not implemented yet. Evaluate all of them on the same next-tile task, mainly tile 16 PSNR:

1. Copy the neighboring tile (the previous tile on the Hilbert curve).
2. A GRU over the prefix.
3. A small transformer over the prefix.

## Decisions

1. Joint training on next-tile prediction only; no reconstruction loss.
2. Pixel L2 loss first.
3. Next-tile prediction from every prefix; uniform prefix lengths first, curriculum later if needed. `train.loss_tail` may restrict the loss to the last prefixes.
4. Eraser and writing vector depend on the state and the tile; full BPTT; zero initial state.
5. Full downsampled ImageNet 64×64, grayscale, no augmentation for now.
6. Tiles are 1D Hilbert-ordered vectors; signal-agnostic MLPs only.
7. d = 1024; k = 128, 256, 512 and lossless.
8. Update: eraser plus unweighted writing vector; RMS normalization before top-k and decoder.
9. No reversible design.
10. Monitor dead latents only.
11. One restorer per top-k branch, with 3/2/1 blocks for k = 128/256/512, before the shared decoder; lossless bypasses the restorers (ported from lpap_v3).

12. No explicit position input; the state must track position itself.

## Scaffold choices to review

These were not settled in the original discussion; the scaffold picks simple defaults:

- One decoder is shared by all four branches.
- Hidden width 1024, feed-forward width 2048, two residual blocks in both the update network and the decoder. The full model has about 46.8M parameters, of which about 25.2M are in the restorers (21.6M without them).
- The recurrent state enters the update MLP raw; the blocks normalize internally.
- Optimizer and training hyperparameters in `configs/default.toml` are placeholders and have not been tuned.

## Open points

- **Data preparation format and pipeline**: resolved; see the Data section. The original train, validation and test splits are preserved.

## Roadmap

1. Port reusable pieces from lpap_v3 and write the design notes (this commit).
2. Write data preparation scripts and the ImageNet loader.
3. First training runs on the full downsampled ImageNet.
4. Baselines and a sweep over k.
