"""Decode the files of GoDe with its own decoder and write every level as a Triangle Splatting checkpoint.

    python decode_levels.py --backbone <GoDe>/backbones/triangle-splatting --run <output of train_levels.py>

``levels/l<k>`` is level k of the progressive file. ``float/l<k>`` holds the same triangles before the quantization of
GoDe, which is the input when our codec is applied to them. The sizes in bytes are written to ``sizes.json``.
"""

import argparse
import json
import os
import sys
from pathlib import Path

FIELDS = {"triangles_points": "_triangles_points", "sigma": "_sigma", "features_dc": "_features_dc", "features_rest": "_features_rest", "opacity": "_opacity"}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    os.chdir(args.backbone)
    sys.path.insert(0, str(Path.cwd()))

    import torch
    from gode.compression import decode_all_levels
    from scene import TriangleModel

    def write(folder, tensors, degree):
        folder = folder / "point_cloud" / "iteration_30000"
        folder.mkdir(parents=True, exist_ok=True)
        torch.save({**tensors, "active_sh_degree": degree}, folder / "point_cloud_state_dict.pt")

    files = max(run.glob("iter_*"), key=lambda path: int(path.name.removeprefix("iter_")))
    dictionary = (files / "zstd_dict.pkl").stat().st_size
    empty = TriangleModel(3)
    empty.pipe = empty.background = None
    final = torch.load(run / "final_float.pt", map_location="cpu")
    sizes, progressive = [], dictionary
    for k, model in enumerate(decode_all_levels(empty, str(files), str(files / "zstd_dict.pkl"))):
        tensors = {name: getattr(model, field).detach().float().cpu().contiguous() for name, field in FIELDS.items()}
        write(run / "levels" / f"l{k}", tensors, int(model.active_sh_degree))
        write(run / "float" / f"l{k}", {name: final[name][final["levels"][k]].float().contiguous().clone() for name in FIELDS}, final["active_sh_degree"])
        progressive += (files / f"lod_{k}.zst").stat().st_size
        single = sum(path.stat().st_size for path in (run / "single" / f"l{k}").iterdir())
        sizes.append({"level": k, "triangles": len(tensors["opacity"]), "progressive_bytes": progressive, "one_level_bytes": single})
        print(sizes[-1], flush=True)
    (run / "sizes.json").write_text(json.dumps(sizes, indent=1) + "\n")


if __name__ == "__main__":
    main()
