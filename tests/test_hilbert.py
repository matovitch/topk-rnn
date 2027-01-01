import pytest
import torch

from topk_rnn.hilbert import d2xy, image_to_tiles, tile_indices, tiles_to_image, xy2d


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
    # Consecutive tiles are edge neighbors.
    for t in range(15):
        a, b = indices[t, 0], indices[t + 1, 0]
        distance = abs(int(a // 64 // 16) - int(b // 64 // 16)) + abs(int(a % 64 // 16) - int(b % 64 // 16))
        assert distance == 1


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
