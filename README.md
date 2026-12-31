# Triangle Splatting Codec

Code for the paper **Post-Training Compression of Triangle Splatting with Appearance Coded on Decoded Geometry** by Rezvan Joshaghani and Steven Cutchin, Boise State University.

The codec compresses a trained [Triangle Splatting](https://github.com/trianglesplatting/triangle-splatting) model into one file. It uses only the trained parameters. It does not need the training images, does not fine-tune the model, and keeps every triangle. The decoder writes a checkpoint that the original renderer loads.

1. **Geometry.** The vertices are rounded to a 16-bit grid, and the integer vertices are coded without loss. The order of the vertices in a triangle and the order of the triangles are free, so the codec chooses orders that are cheap to code.
2. **Appearance.** The encoder and the decoder build the same octree from the decoded triangles. The spherical harmonics (SH) color and the blur parameter sigma are transformed on this octree with the region-adaptive hierarchical transform (RAHT), quantized with one step, and entropy coded. The file stores nothing about the tree.
3. **Opacity.** The opacity logits are stored with 8 bits and Zstandard.

## Results

The first columns give the fixed setting of the paper, with 16 bits per vertex coordinate and a step of 0.15. The last columns give the compression ratio at the target PSNR drop of each dataset (0.82 dB for Mip-NeRF 360, 0.38 dB for Tanks and Temples, and 0.12 dB for Deep Blending) for this codec and for the sorted-grid JPEG XL baseline.

| scene | triangles (M) | size (MiB) | ratio | PSNR drop (dB) | ratio at target | baseline at target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bicycle | 3.86 | 44.47 | 19.52 | 0.275 | 28.26 | 14.32 |
| bonsai | 3.20 | 33.07 | 21.79 | 0.640 | 23.16 | 14.55 |
| counter | 3.54 | 40.25 | 19.77 | 0.242 | 25.64 | 14.04 |
| flowers | 3.89 | 50.04 | 17.48 | 0.115 | 29.05 | 14.97 |
| garden | 3.88 | 50.65 | 17.24 | 0.281 | 23.27 | 12.59 |
| kitchen | 3.41 | 38.28 | 20.03 | 0.465 | 23.09 | 13.30 |
| room | 3.36 | 30.44 | 24.88 | 0.413 | 29.31 | 15.89 |
| stump | 3.91 | 45.59 | 19.32 | 0.252 | 30.24 | 13.84 |
| treehill | 3.88 | 43.94 | 19.87 | 0.103 | 32.75 | 17.37 |
| train | 3.49 | 31.70 | 24.76 | 0.267 | 33.50 | 15.37 |
| truck | 2.78 | 29.02 | 21.54 | 0.169 | 27.46 | 14.26 |
| drjohnson | 3.67 | 32.72 | 25.21 | 0.212 | 20.33 | 9.88 |
| playroom | 3.73 | 35.31 | 23.74 | 0.163 | 20.78 | 10.07 |
| **mean** | | **38.88** | **21.17** | **0.277** | **26.68** | **13.88** |

GoDe differs from this codec in three points: it uses the training images, removes triangles, and writes a progressive file. At the target drops, the file of this codec is smaller on four scenes, and the file of GoDe is smaller on four. GoDe does not reach the target on the other five scenes.

With eight threads on a CPU, encoding takes between 64 and 110 seconds, and decoding takes between 21 and 46 seconds. Up to 7 GB of memory is needed for the scenes in the table.

## Installation

Python 3.10 or later is required. The codec does not need a GPU.

```
git clone https://github.com/rezvanjoshaghani/triangle-splatting-codec
cd triangle-splatting-codec
pip install .
```

## Usage

The input is the output folder of a Triangle Splatting training, or its `point_cloud_state_dict.pt`.

```
tscodec encode output/truck truck.tsc
tscodec info truck.tsc
tscodec decode truck.tsc decoded/truck
```

`--step` sets the quantization step of the appearance, and the default is 0.15. A larger step gives a smaller file with a lower quality. The paper uses steps between 0.0375 and 1.2. `--bits` sets the precision of the vertices, and the default is 16.

The same functions are available in Python:

```python
import tscodec

model = tscodec.load_model("output/truck")
data = tscodec.encode(model, step=0.15)
decoded = tscodec.decode(data)
tscodec.save_model(decoded, "decoded/truck")
```

The triangles of the decoded model are in the order of the codec, which differs from the order in the input. Rendering does not depend on this order.

**Rendering.** To render a decoded model with the original implementation, copy `cfg_args`, `cameras.json`, and `input.ply` from the training output to the decoded folder. Then run `render.py` and `metrics.py` of Triangle Splatting on this folder.

## Baselines

The baselines need more packages, which `pip install ".[baselines]"` installs.

| script | content |
| --- | --- |
| `baselines/sorted_grid_jxl.py` | The sorted-grid JPEG XL baseline. It applies the image-based strategy of [GSICO](https://arxiv.org/abs/2601.14510) to triangles: the triangles are sorted into a square grid with [PLAS](https://github.com/fraunhoferhhi/PLAS), and each parameter is coded as an image with JPEG XL. It is our adaptation and not the code of the GSICO authors. |
| `baselines/gode_format.py` | The direct coder. It writes all triangles of the model in the file format of [GoDe](https://github.com/gaussians-on-demand/GoDe), without removal or fine-tuning. |
| `baselines/gode/run.sh` | Runs GoDe itself on a trained model with the three settings of the paper, and decodes each level to a checkpoint. |

```
python baselines/sorted_grid_jxl.py encode output/truck truck.jxls --distance 1.0 --grid truck_grid.npy
python baselines/sorted_grid_jxl.py decode truck.jxls decoded/truck_jxl
python baselines/gode_format.py output/truck truck.gode --decoded decoded/truck_gode
GODE=<clone of GoDe> bash baselines/gode/run.sh output/truck data/truck tandt full gode_output/truck
```

The sort of the first baseline should run on a GPU. The last command needs the environment of GoDe, a CUDA GPU, and commit `c83695cf99f3f3354a7b0e044892e4f9a507fcff` of GoDe. The arguments are explained at the top of the script. The levels in `float/` can be compressed with `tscodec` to combine the removal of triangles in GoDe with this codec.

## File format

A file has an identification of 8 bytes, a version, a JSON header, and three segments for the geometry, the appearance, and the opacity. Each segment has a checksum. The arithmetic and the Huffman streams, the geometry segment, and the opacity segment are the same as in the evaluation of the paper, and the decoded values are identical. The header and the description of the appearance segment are shorter than in the evaluation, so a file is 6.5–7.0 KiB smaller than the paper reports at the default step.

For each group of coefficients, the encoder keeps the lossless form with the smallest estimated size, which is the size of its arrays before DEFLATE plus 300 bytes per array.

| module | content |
| --- | --- |
| `tscodec/codec.py` | File container, opacity, `encode`, and `decode` |
| `tscodec/geometry.py` | Vertex grid, vertex sort, canonical order, and the lossless geometry coder |
| `tscodec/octree.py` | Octree of the decoded triangles and RAHT |
| `tscodec/appearance.py` | Color frame, quantization, and the choice of the entropy coder |
| `tscodec/rans.py`, `arithmetic.py`, `huffman.py` | Entropy coders |
| `tscodec/model.py` | Checkpoints of Triangle Splatting |

The tests run with `pip install ".[test]"` and `pytest`.

## Citation

```bibtex
@misc{joshaghani2026triangle,
  title  = {Post-Training Compression of Triangle Splatting with Appearance Coded on Decoded Geometry},
  author = {Joshaghani, Rezvan and Cutchin, Steven},
  year   = {2026}
}
```

## Acknowledgments

This work builds on [Triangle Splatting](https://github.com/trianglesplatting/triangle-splatting) by Held et al. and on RAHT by de Queiroz and Chou. The baselines use PLAS by Morgenstern et al. and GoDe by Di Sario et al.

## License

The code is released under the [MIT License](LICENSE). Triangle Splatting, PLAS, and GoDe have their own licenses.
