"""Run GoDe's own ``scalable_train.py`` and keep two results that it does not write.

    python train_levels.py --backbone <GoDe>/backbones/triangle-splatting -- <arguments of scalable_train.py>

No file of GoDe is changed. After the last snapshot, the script saves (1) the fine-tuned triangles before quantization
with the mask of each level (``final_float.pt``), and (2) one file per level that holds only this level, written by the
encoder of GoDe (``single/l<k>``). The quantizers are restored before each file, so all files use the same ones.
"""

import os
import sys
from pathlib import Path


def main():
    split = sys.argv.index("--")
    backbone = Path(sys.argv[sys.argv.index("--backbone", 0, split) + 1]).resolve()
    os.chdir(backbone)
    sys.path.insert(0, str(backbone))
    sys.argv = [str(backbone / "scalable_train.py"), *sys.argv[split + 1 :]]

    import scalable_train
    import torch
    from gode import compression, trainer
    from gode.evaluation import capture_quantizers, restore_quantizers

    snapshot = trainer.snapshot

    def snapshot_and_keep(scene, model, masks, args, iteration, train_time_s, rows):
        result = snapshot(scene, model, masks, args, iteration, train_time_s, rows)
        if int(iteration) != args.ft_iterations:
            return result
        root, levels = Path(args.model_path), list(reversed(masks))  # level 0 is the coarsest
        with torch.no_grad():
            parameters = {name.lstrip("_"): getattr(model, name).detach().cpu() for name in model.primitive_names() if name != "_mask"}
            torch.save({**parameters, "active_sh_degree": int(model.active_sh_degree), "levels": [mask.cpu() for mask in levels]}, root / "final_float.pt")
            state = capture_quantizers(model)
            for k, mask in enumerate(levels):
                folder = root / "single" / f"l{k}"
                folder.mkdir(parents=True, exist_ok=True)
                compression.encode(model, [mask], str(folder), quantize=True, dict_size=args.dict_size)
                restore_quantizers(model, state)
        return result

    trainer.snapshot = snapshot_and_keep
    scalable_train.main()


if __name__ == "__main__":
    main()
