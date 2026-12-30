"""Sorted-grid JPEG XL baseline: the image-based strategy of GSICO applied to triangles.

The triangles are placed in a square grid with PLAS, the sorting method of Morgenstern et al., so that similar triangles
are close to each other. Every parameter is then an image of this grid. The nine integer vertex coordinates, the opacity
and the mask of the used cells are lossless, and the SH coefficients and sigma are lossy with one JPEG XL distance.

    python baselines/sorted_grid_jxl.py encode <model> <file> --distance 1.0 [--grid grid.npy]
    python baselines/sorted_grid_jxl.py decode <file> <model>

The sort takes a long time without a GPU. ``--grid`` saves it, or loads it when the file exists, since it does not
depend on the distance.
"""

import argparse
import io
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tscodec import TriangleModel, geometry, load_model, save_model  # noqa: E402
from tscodec.appearance import TO_GRAY, TO_RGB  # noqa: E402

BITS, EFFORT = 16, 5


def _jxl():
    import imagecodecs

    return imagecodecs


def _to_gray(values):
    return (values.astype(np.float64) @ TO_GRAY.T).astype(np.float32)


def sort_to_grid(model, device=None):
    """The triangle in each cell of the smallest square grid, and -1 in the empty cells."""
    import torch
    from plas import sort_with_plas

    count = len(model)
    grid, low, step = geometry.quantize(model.triangles_points, BITS)
    opacity = model.opacity.astype(np.float64)
    finite = opacity[np.isfinite(opacity)]
    features = np.concatenate(
        [
            geometry.dequantize(grid, low, step).mean(axis=1),
            _to_gray(model.features_dc).reshape(count, -1),
            _to_gray(model.features_rest).reshape(count, -1),
            model.sigma.reshape(count, 1),
            np.clip(opacity, finite.min(), finite.max()).astype(np.float32),
        ],
        axis=1,
    ).astype(np.float32)
    mean = features.mean(axis=0, dtype=np.float64).astype(np.float32)
    deviation = features.std(axis=0, dtype=np.float64).astype(np.float32)
    features -= mean
    features /= np.where(deviation > 1e-8, deviation, np.float32(1.0))

    side = math.ceil(math.sqrt(count))
    cells = np.zeros((side * side, features.shape[1]), dtype=np.float32)  # an empty cell has the mean of each value
    cells[:count] = features
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    image = torch.from_numpy(np.ascontiguousarray(cells.T.reshape(-1, side, side))).to(device)
    _, order = sort_with_plas(image, min_blur_radius=1, improvement_break=1e-5, seed=0, verbose=False)
    order = order.cpu().numpy().astype(np.int64).reshape(side, side)
    return np.where(order < count, order, -1)


def encode(model, distance, cells):
    """``cells`` is the grid of :func:`sort_to_grid`. Returns the bytes of the file."""
    jxl, used = _jxl(), cells >= 0
    index = cells[used]
    if len(index) != len(model) or not np.array_equal(np.sort(index), np.arange(len(model))):
        raise ValueError("the grid does not hold every triangle once")
    images, limits = {}, {}

    def lossless(values, dtype):
        image = np.zeros(cells.shape, dtype=dtype)
        image[used] = values[index]
        return np.frombuffer(jxl.jpegxl_encode(image, lossless=True, effort=EFFORT), dtype=np.uint8)

    def lossy(name, values):
        values = values.astype(np.float64)
        low, high = float(values.min()), float(values.max())
        image = np.zeros(cells.shape, dtype=np.float32)
        image[used] = ((values[index] - low) / (high - low if high > low else 1.0)).astype(np.float32)
        images[name] = np.frombuffer(jxl.jpegxl_encode(image, distance=distance, effort=EFFORT), dtype=np.uint8)
        limits[name] = [low, high]

    images["mask"] = np.frombuffer(jxl.jpegxl_encode(used.astype(np.uint8), lossless=True, effort=EFFORT), dtype=np.uint8)
    grid, vertex_min, vertex_step = geometry.quantize(model.triangles_points, BITS)
    best = None
    for axis in range(3):  # the vertex sort of our codec, on the axis with the smallest images
        coordinates = geometry.sort_vertices(grid, axis).reshape(-1, 9)
        coded = [lossless(coordinates[:, k], np.uint16) for k in range(9)]
        if best is None or sum(map(len, coded)) < sum(map(len, best)):
            best = coded
    images.update({f"vertex_{k}": image for k, image in enumerate(best)})
    color = np.concatenate([_to_gray(model.features_dc), _to_gray(model.features_rest)], axis=1)
    for k in range(color.shape[1]):
        for c in range(3):
            lossy(f"sh_{k}_{c}", color[:, k, c])
    lossy("sigma", model.sigma[:, 0])
    opacity = model.opacity[:, 0].astype(np.float64)
    finite = opacity[np.isfinite(opacity)]
    low, high = float(finite.min()), float(finite.max())
    codes = np.rint((np.clip(opacity, low, high) - low) * (255 / (high - low if high > low else 1.0)))
    images["opacity"], limits["opacity"] = lossless(codes, np.uint8), [low, high]

    info = {"vertex_min": vertex_min.tolist(), "vertex_step": vertex_step.tolist(), "limits": limits,
            "sh_coefficients": color.shape[1], "active_sh_degree": model.active_sh_degree}
    buffer = io.BytesIO()
    np.savez(buffer, info=np.array(json.dumps(info)), **images)
    return buffer.getvalue()


def decode(data):
    jxl, archive = _jxl(), np.load(io.BytesIO(data), allow_pickle=False)
    info = json.loads(str(archive["info"]))

    def image(name):
        return jxl.jpegxl_decode(archive[name].tobytes())

    used = image("mask").astype(bool)

    def scaled(name, levels=1):
        low, high = info["limits"][name]
        return low + image(name)[used].astype(np.float64) * ((high - low) / levels)

    grid = np.stack([image(f"vertex_{k}")[used].astype(np.int64) for k in range(9)], axis=1).reshape(-1, 3, 3)
    color = np.stack([[scaled(f"sh_{k}_{c}") for c in range(3)] for k in range(info["sh_coefficients"])], dtype=np.float32).transpose(2, 0, 1)
    return TriangleModel(
        triangles_points=geometry.dequantize(grid, info["vertex_min"], info["vertex_step"]),
        sigma=scaled("sigma").astype(np.float32)[:, None],
        opacity=scaled("opacity", 255).astype(np.float32)[:, None],
        features_dc=(color[:, :1].astype(np.float64) @ TO_RGB.T).astype(np.float32),
        features_rest=(color[:, 1:].astype(np.float64) @ TO_RGB.T).astype(np.float32),
        active_sh_degree=info["active_sh_degree"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("encode")
    command.add_argument("model", type=Path)
    command.add_argument("file", type=Path)
    command.add_argument("--distance", type=float, default=1.0, help="JPEG XL distance of the lossy images")
    command.add_argument("--grid", type=Path, help="NumPy file (.npy) that keeps the sorted grid")
    command = commands.add_parser("decode")
    command.add_argument("file", type=Path)
    command.add_argument("model", type=Path)
    args = parser.parse_args()
    if args.command == "decode":
        print("written to", save_model(decode(args.file.read_bytes()), args.model))
        return
    model = load_model(args.model)
    if args.grid and args.grid.exists():
        cells = np.load(args.grid)
    else:
        cells = sort_to_grid(model)
        if args.grid:
            np.save(args.grid, cells)
    data = encode(model, args.distance, cells)
    args.file.write_bytes(data)
    print(f"{model.nbytes / 2**20:.2f} MiB to {len(data) / 2**20:.2f} MiB ({model.nbytes / len(data):.2f}x)")


if __name__ == "__main__":
    main()
