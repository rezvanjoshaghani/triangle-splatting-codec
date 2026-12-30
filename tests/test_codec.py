"""Round trips on small synthetic models."""

import numpy as np
import pytest

import tscodec
from tscodec import appearance, arithmetic, geometry, huffman
from tscodec.octree import build_octree, forward, inverse


def make_model(count=5000, sh_rest=15, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(count, 1, 3)) * [4.0, 1.0, 2.0]
    color = np.sin(centers) + 0.1 * rng.normal(size=(count, 1, 3))
    return tscodec.TriangleModel(
        triangles_points=(centers + 0.02 * rng.normal(size=(count, 3, 3))).astype(np.float32),
        sigma=rng.normal(size=(count, 1)).astype(np.float32),
        opacity=(3 * rng.normal(size=(count, 1))).astype(np.float32),
        features_dc=color.astype(np.float32),
        features_rest=(0.1 * rng.normal(size=(count, sh_rest, 3))).astype(np.float32),
        active_sh_degree=3,
    )


def canonical(model, bits=16):
    grid, low, step = geometry.quantize(model.triangles_points, bits)
    _, vertices, order = geometry.encode(grid, bits)
    return model.reorder(order), vertices, geometry.dequantize(vertices, low, step)


@pytest.mark.parametrize("step", [0.0375, 0.15, 1.2])
@pytest.mark.parametrize("sh_rest", [15, 0])
def test_file_round_trip(step, sh_rest):
    model = make_model(sh_rest=sh_rest)
    data = tscodec.encode(model, step=step)
    decoded = tscodec.decode(data)
    reference, _, vertices = canonical(model)
    assert np.array_equal(decoded.triangles_points, vertices)
    # The transform is orthonormal, so the mean squared error is at most a quarter of the squared step.
    for name in ("sigma", "features_dc", "features_rest"):
        error = getattr(decoded, name) - getattr(reference, name)
        assert error.shape == getattr(reference, name).shape
        assert error.size == 0 or np.mean(error**2) <= step**2 / 4 * 1.001
    spread = model.opacity.max() - model.opacity.min()
    assert np.abs(decoded.opacity - reference.opacity).max() <= spread / 510 * 1.001


def test_file_does_not_depend_on_the_triangle_order():
    model = make_model()
    shuffled = model.reorder(np.random.default_rng(1).permutation(len(model)))
    assert tscodec.encode(model) == tscodec.encode(shuffled)


def test_damaged_file_is_refused():
    data = bytearray(tscodec.encode(make_model(count=200)))
    data[-1] ^= 1
    with pytest.raises(ValueError, match="damaged"):
        tscodec.decode(bytes(data))


@pytest.mark.parametrize("bits", [1, 8, 16, 21])
@pytest.mark.parametrize("count", [1, 2, 3000])
def test_geometry_is_lossless(bits, count):
    grid = np.random.default_rng(bits).integers(0, 1 << bits, size=(count, 3, 3))
    grid[count // 2 :] = grid[: count - count // 2]  # duplicates
    segment, vertices, order = geometry.encode(grid, bits)
    assert np.array_equal(geometry.decode(segment), vertices)
    assert np.array_equal(np.sort(order), np.arange(count))


def test_transform_is_orthonormal():
    grid = np.random.default_rng(3).integers(0, 40, size=(2000, 3, 3))  # many triangles share a voxel
    values = np.random.default_rng(4).normal(size=(2000, 18))
    tree = build_octree(grid, 6)
    coefficients = forward(tree, values)
    assert np.allclose(inverse(tree, coefficients), values)
    assert np.isclose((coefficients**2).sum(), (values**2).sum())


@pytest.mark.parametrize("scale", [0.0, 0.05, 1.0, 30.0, 1e6])
def test_lossless_forms(scale):
    rng = np.random.default_rng(5)
    values = np.rint(scale * rng.standard_cauchy(size=(1003, 6))).clip(-(2**30), 2**30).astype(np.int32)
    level = np.sort(rng.integers(0, 40, size=1003))
    gray = rng.integers(-5, 6, size=1003).astype(np.int32)
    assert np.array_equal(arithmetic.decode(arithmetic.encode(values, level, gray), values.shape, level, gray), values)
    assert np.array_equal(huffman.decode(*huffman.encode(values), values.shape), values)
    for form, arrays in appearance._forms(values, level, gray):
        assert np.array_equal(appearance._read_form(form, arrays, values.shape, level, gray), values), form


def test_checkpoint_round_trip(tmp_path):
    pytest.importorskip("torch")
    model = make_model(count=50)
    tscodec.save_model(model, tmp_path)
    loaded = tscodec.load_model(tmp_path)
    assert loaded.active_sh_degree == 3
    assert all(np.array_equal(getattr(loaded, name), getattr(model, name)) for name in ("triangles_points", "sigma", "opacity", "features_dc", "features_rest"))
