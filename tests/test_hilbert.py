import pytest
import torch

from topk_rnn.hilbert import d2xy, image_to_tiles, tile_box, tile_indices, tiles_to_image, xy2d


@pytest.mark.parametrize("n", [4, 16])
def test_hilbert_inverse_and_adjacency(n: int) -> None:
    points = [d2xy(n, d) for d in range(n * n)]
    assert len(set(points)) == n * n
    assert all(xy2d(n, x, y) == d for d, (x, y) in enumerate(points))
    for (x0, y0), (x1, y1) in zip(points, points[1:], strict=False):
        assert abs(x0 - x1) + abs(y0 - y1) == 1


def test_image_round_trip_and_layout() -> None:
    image = torch.arange(64 * 64).reshape(64, 64)
    tiles = image_to_tiles(image)
    assert tiles.shape == (16, 256)
    assert torch.equal(tiles_to_image(tiles), image)
    batch = torch.stack([image, image.flip(0)])
    assert torch.equal(tiles_to_image(image_to_tiles(batch)), batch)

    indices = tile_indices()
    for t in range(16):
        ys, xs = indices[t] // 64 // 16, indices[t] % 64 // 16
        assert ys.unique().numel() == 1 and xs.unique().numel() == 1


def test_chunks_are_squares_and_sequence_is_continuous() -> None:
    indices = tile_indices()
    squares = set()
    for t in range(16):
        ys, xs = indices[t] // 64, indices[t] % 64
        y0, x0 = int(ys.min()), int(xs.min())
        assert int(ys.max()) - y0 == 15 and int(xs.max()) - x0 == 15
        assert y0 % 16 == 0 and x0 % 16 == 0
        assert indices[t].unique().numel() == 256
        squares.add((y0, x0))
    assert len(squares) == 16
    # Consecutive pixels are edge neighbors along the whole sequence, including tile boundaries.
    sequence = indices.flatten().tolist()
    assert len(sequence) == 64 * 64 and len(set(sequence)) == 64 * 64
    for a, b in zip(sequence, sequence[1:], strict=False):
        assert abs(a // 64 - b // 64) + abs(a % 64 - b % 64) == 1


def test_tile_box_matches_mapping() -> None:
    indices = tile_indices()
    boxes = []
    for t in range(16):
        x0, y0, width, height = tile_box(t)
        ys, xs = indices[t] // 64, indices[t] % 64
        assert (x0, y0, width, height) == (int(xs.min()), int(ys.min()), 16, 16)
        covered = {(x0 + dx, y0 + dy) for dy in range(height) for dx in range(width)}
        assert covered == set(zip(xs.tolist(), ys.tolist(), strict=True))
        boxes.append((x0, y0, width, height))
    # Last four tiles (13-16, 0-based 12-15) occupy four distinct squares of the 4×4 tile grid.
    last4 = boxes[12:]
    assert len({(x0, y0) for x0, y0, _, _ in last4}) == 4
    with pytest.raises(ValueError):
        tile_box(16)


def test_hilbert_is_more_local_than_raster() -> None:
    # Points close along the Hilbert curve are usually close in 2D.
    hilbert = [d2xy(16, d) for d in range(256)]
    raster = [(d % 16, d // 16) for d in range(256)]

    def spread(points: list[tuple[int, int]]) -> float:
        lag = 8
        return sum(
            abs(points[i][0] - points[i + lag][0]) + abs(points[i][1] - points[i + lag][1])
            for i in range(len(points) - lag)
        ) / (len(points) - lag)

    assert spread(hilbert) < spread(raster)
