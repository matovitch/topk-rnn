# Hilbert ordering adapted from lpap_v3 src/lpap/data.py
"""One continuous 64×64 Hilbert curve cut into 16 chunks of 256 pixels: (…, 64, 64) images ↔ (…, 16, 256) tiles."""

from __future__ import annotations

import functools

import torch
from jaxtyping import Int

GRID = 4
TILE = 16
SIDE = GRID * TILE


def _check_side(n: int) -> None:
    if n <= 0 or n & (n - 1):
        raise ValueError(f"side must be a positive power of two, got {n}")


def d2xy(n: int, d: int) -> tuple[int, int]:
    """Hilbert index → (x, y) on an n×n grid; x is the column, y the row."""
    _check_side(n)
    if not 0 <= d < n * n:
        raise ValueError(f"Hilbert index must lie in [0, {n * n}), got {d}")
    x = y = 0
    scale = 1
    while scale < n:
        rx = 1 & (d // 2)
        ry = 1 & (d ^ rx)
        if ry == 0:
            if rx == 1:
                x, y = scale - 1 - x, scale - 1 - y
            x, y = y, x
        x += scale * rx
        y += scale * ry
        d //= 4
        scale *= 2
    return x, y


def xy2d(n: int, x: int, y: int) -> int:
    """(x, y) → Hilbert index on an n×n grid; inverse of d2xy."""
    _check_side(n)
    if not (0 <= x < n and 0 <= y < n):
        raise ValueError(f"coordinates must lie in [0, {n}), got {(x, y)}")
    d = 0
    scale = n // 2
    while scale > 0:
        rx = int((x & scale) > 0)
        ry = int((y & scale) > 0)
        d += scale * scale * ((3 * rx) ^ ry)
        if ry == 0:
            if rx == 1:
                x = scale - 1 - x
                y = scale - 1 - y
            x, y = y, x
        scale //= 2
    return d


@functools.cache
def tile_indices() -> Int[torch.Tensor, "16 256"]:
    """Row-major pixel index in the 64×64 image for every tile and within-tile position.

    The tiles are consecutive chunks of one 64×64 Hilbert curve, so the sequence is continuous across tile
    boundaries. Each chunk covers one 16×16 square, traversed with the rotation or reflection that keeps the
    curve continuous.
    """
    curve = [y * SIDE + x for x, y in (d2xy(SIDE, d) for d in range(SIDE * SIDE))]
    chunk = TILE * TILE
    return torch.tensor([curve[t * chunk : (t + 1) * chunk] for t in range(GRID * GRID)], dtype=torch.long)


def image_to_tiles(images: torch.Tensor) -> torch.Tensor:
    """Split (…, 64, 64) grayscale images into (…, 16, 256) tiles cut from one continuous Hilbert curve."""
    if tuple(images.shape[-2:]) != (SIDE, SIDE):
        raise ValueError(f"expected images of shape (…, {SIDE}, {SIDE}), got {tuple(images.shape)}")
    return images.flatten(-2)[..., tile_indices().to(images.device)]


def tiles_to_image(tiles: torch.Tensor) -> torch.Tensor:
    """Inverse of image_to_tiles: (…, 16, 256) → (…, 64, 64)."""
    if tuple(tiles.shape[-2:]) != (GRID * GRID, TILE * TILE):
        raise ValueError(f"expected tiles of shape (…, 16, 256), got {tuple(tiles.shape)}")
    flat = tiles.flatten(-2)
    out = torch.empty_like(flat)
    out[..., tile_indices().flatten().to(tiles.device)] = flat
    return out.unflatten(-1, (SIDE, SIDE))


def tile_box(tile: int) -> tuple[int, int, int, int]:
    """Axis-aligned pixel box of `tile` in the 64×64 image: (x0, y0, width, height).

    x is the column and y the row. Derived from `tile_indices`, so the box follows the Hilbert layout.
    """
    n_tiles = GRID * GRID
    if not 0 <= tile < n_tiles:
        raise ValueError(f"tile index must lie in [0, {n_tiles}), got {tile}")
    indices = tile_indices()[tile]
    ys, xs = indices // SIDE, indices % SIDE
    x0, y0 = int(xs.min()), int(ys.min())
    return x0, y0, int(xs.max()) - x0 + 1, int(ys.max()) - y0 + 1


def last_tile_outlines(last_n: int, num_tiles: int = GRID * GRID) -> list[tuple[float, float, float, float]]:
    """Matplotlib Rectangle (x, y, width, height) for each of the last `last_n` tiles.

    Boxes come from `tile_box`. Pixel (0, 0) is centered at the origin of `imshow`, so each box is shifted by −0.5.
    """
    if not 1 <= last_n <= num_tiles:
        raise ValueError(f"last_n must lie in [1, {num_tiles}], got {last_n}")
    boxes = []
    for tile in range(num_tiles - last_n, num_tiles):
        x0, y0, width, height = tile_box(tile)
        boxes.append((x0 - 0.5, y0 - 0.5, float(width), float(height)))
    return boxes
