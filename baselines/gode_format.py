"""Direct coder in the file format of GoDe, without its removal or fine-tuning of triangles.

The triangles are sorted by the Morton code of their centroids. The vertices and sigma become 16-bit floats, and the SH
coefficients and the opacity become 8-bit integers. Every array is one Zstandard stream with a trained dictionary. The
format follows ``gode/streams.py`` in the released code of GoDe (commit c83695c, MIT License, Copyright (c) 2026
gaussians-on-demand), with one level of detail.

    python baselines/gode_format.py <model> <file> [--decoded <model>]

The arrays are pickled, as in GoDe. The script therefore decodes only the file that it has just written.
"""

import argparse
import pickle
import struct
import sys
from pathlib import Path

import numpy as np
import zstandard

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tscodec import TriangleModel, load_model, save_model  # noqa: E402
from tscodec.geometry import morton_encode  # noqa: E402

CENTROID_BITS = 21
DICTIONARY_BYTES = 256 * 1024
WINDOW_LOG = 27
COLOR = ("f_dc", "f_rest")


def _dumps(value):
    return pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)


def _quantize(values, signed):
    """One affine 8-bit quantizer for the whole array, with the limits that PyTorch's default observer finds."""
    import torch

    dtype = torch.qint8 if signed else torch.quint8
    data = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))
    quantizer = torch.ao.quantization.FakeQuantize(dtype=dtype)
    quantizer(data.reshape(-1))
    scale, zero = float(quantizer.scale), int(quantizer.zero_point)
    return torch.quantize_per_tensor(data, scale, zero, dtype).int_repr().numpy(), scale, zero


def _train_dictionary(arrays, block=1024, rows=128, limit=80_000):
    """Train on pieces of 128 rows, which are drawn in blocks of 1024 rows."""
    count, samples = len(next(iter(arrays.values()))), []
    for b in np.random.default_rng(1234).permutation(max(1, count // block)):
        stop = min((b + 1) * block, count)
        for start in range(b * block, stop, rows):
            samples += [_dumps(array[start : min(start + rows, stop)]) for array in arrays.values()]
        if len(samples) >= limit:
            break
    return zstandard.train_dictionary(DICTIONARY_BYTES, samples)


def _compressors(dictionary):
    """Level 22 without and with long matches. The smaller stream is kept."""
    long = zstandard.ZstdCompressionParameters.from_level(22, enable_ldm=True, window_log=WINDOW_LOG, ldm_min_match=64,
                                                          ldm_hash_log=22, ldm_bucket_size_log=3, ldm_hash_rate_log=4)
    return (zstandard.ZstdCompressor(level=22, dict_data=dictionary, write_content_size=False, threads=-1),
            zstandard.ZstdCompressor(compression_params=long, dict_data=dictionary))


def encode(model):
    """Returns the file and the two dictionaries. Both count in the size."""
    count = len(model)
    points = model.triangles_points
    centroids = points.mean(axis=1)
    low = centroids.min(axis=0)
    span = np.maximum(centroids.max(axis=0) - low, 1e-7)
    order = np.argsort(morton_encode(((2**CENTROID_BITS - 1) * (centroids - low) / span).astype(np.int64)), kind="stable")
    with np.errstate(over="ignore"):
        opacity = _quantize(1.0 / (1.0 + np.exp(-model.opacity.reshape(count, 1))), signed=False)
    color = {"f_dc": _quantize(model.features_dc, signed=True), "f_rest": _quantize(model.features_rest, signed=True)}
    groups = {
        "geom": {"triangles_points": points.astype(np.float16), "sigma": model.sigma.astype(np.float16), "opacity": opacity[0]},
        "features": {name: color[name][0] for name in COLOR},
    }
    if not all(np.isfinite(groups["geom"][name]).all() for name in ("triangles_points", "sigma")):
        raise ValueError("a value does not fit into a 16-bit float")
    meta = {
        "geom": {"quantized": True, "opacity_scale": opacity[1], "opacity_zp": opacity[2]},
        "features": {"quantized": True, "active_sh_degree": model.active_sh_degree,
                     **{f"{name}_{key}": color[name][i] for name in COLOR for i, key in ((1, "scale"), (2, "zp"))}},
    }
    streams, dictionaries = {}, {}
    for group, arrays in groups.items():
        dictionary = _train_dictionary(arrays)  # on the triangles in the order of the model
        dictionaries[group] = dictionary.as_bytes()
        values = {"meta": {**meta[group], "arrays": list(arrays)}, **{name: np.ascontiguousarray(array[order]) for name, array in arrays.items()}}
        for name, value in values.items():
            streams[f"{group}/{name}"] = min((c.compress(_dumps(value)) for c in _compressors(dictionary)), key=len)
    parts = [struct.pack("<HQ", len(name), len(stream)) + name.encode() + stream for name, stream in streams.items()]
    return b"GODEZST1" + struct.pack("<I", len(streams)) + b"".join(parts), _dumps(dictionaries)


def decode(data, dictionaries):
    """Decode the output of :func:`encode`. Do not use it on files from others, since unpickling can run code."""
    dictionaries = {group: zstandard.ZstdCompressionDict(blob) for group, blob in pickle.loads(dictionaries).items()}
    values, offset = {}, 12
    for _ in range(struct.unpack_from("<I", data, 8)[0]):
        name_length, length = struct.unpack_from("<HQ", data, offset)
        offset += 10 + name_length
        name = data[offset - name_length : offset].decode()
        decompressor = zstandard.ZstdDecompressor(dict_data=dictionaries[name.split("/")[0]], max_window_size=1 << WINDOW_LOG)
        with decompressor.stream_reader(data[offset : offset + length]) as reader:
            values[name] = pickle.loads(reader.read())
        offset += length

    def scaled(group, name):
        meta = values[f"{group}/meta"]
        return (values[f"{group}/{name}"].astype(np.float32) - meta[f"{name}_zp"]) * np.float32(meta[f"{name}_scale"])

    opacity = np.clip(scaled("geom", "opacity"), 1e-6, 1 - 1e-6)
    return TriangleModel(
        triangles_points=values["geom/triangles_points"].astype(np.float32),
        sigma=values["geom/sigma"].astype(np.float32),
        opacity=np.log(opacity / (1 - opacity)).astype(np.float32),
        features_dc=scaled("features", "f_dc"),
        features_rest=scaled("features", "f_rest"),
        active_sh_degree=values["features/meta"]["active_sh_degree"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("file", type=Path, help="file to write; the dictionaries are written next to it")
    parser.add_argument("--decoded", type=Path, help="also write the decoded model")
    args = parser.parse_args()
    model = load_model(args.model)
    data, dictionaries = encode(model)
    args.file.write_bytes(data)
    args.file.with_name(args.file.name + ".dict").write_bytes(dictionaries)
    size = len(data) + len(dictionaries)
    print(f"{model.nbytes / 2**20:.2f} MiB to {size / 2**20:.2f} MiB ({model.nbytes / size:.2f}x)")
    if args.decoded:
        print("written to", save_model(decode(data, dictionaries), args.decoded))


if __name__ == "__main__":
    main()
