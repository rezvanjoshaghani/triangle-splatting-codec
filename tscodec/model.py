"""Read and write the checkpoints of the original Triangle Splatting implementation."""

from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np

CHECKPOINT = "point_cloud_state_dict.pt"


@dataclass(frozen=True)
class TriangleModel:
    """The trained parameters of ``N`` triangles, as they are stored in the checkpoint (before any activation)."""

    triangles_points: np.ndarray  # [N, 3, 3] vertices
    sigma: np.ndarray  # [N, 1]
    opacity: np.ndarray  # [N, 1] logits
    features_dc: np.ndarray  # [N, 1, 3] SH coefficients of degree 0, RGB
    features_rest: np.ndarray  # [N, K, 3] SH coefficients of the higher degrees, RGB
    active_sh_degree: int

    def __len__(self):
        return len(self.triangles_points)

    @property
    def nbytes(self):
        """Size of the uncompressed model: every parameter in 32 bits, and the SH degree."""
        return sum(getattr(self, name).nbytes for name in ARRAYS) + 4

    def reorder(self, order):
        return replace(self, **{name: getattr(self, name)[order] for name in ARRAYS})


ARRAYS = tuple(field.name for field in fields(TriangleModel) if field.name != "active_sh_degree")


def find_checkpoint(path):
    """``path`` is a checkpoint file or the output folder of a training run, where the last iteration is taken."""
    path = Path(path)
    if path.is_file():
        return path
    found = sorted(path.glob(f"point_cloud/iteration_*/{CHECKPOINT}"), key=lambda p: int(p.parent.name.split("_")[1]))
    if not found:
        raise FileNotFoundError(f"no {CHECKPOINT} in {path}")
    return found[-1]


def load_model(path):
    import torch

    state = torch.load(find_checkpoint(path), map_location="cpu", weights_only=True)
    arrays = {name: state[name].detach().numpy().astype(np.float32) for name in ARRAYS}
    return TriangleModel(**arrays, active_sh_degree=int(state["active_sh_degree"]))


def save_model(model, path):
    """Write a checkpoint that the original renderer loads. A path without the suffix ``.pt`` is a training folder."""
    import torch

    path = Path(path)
    if path.suffix != ".pt":
        path = path / "point_cloud" / "iteration_30000" / CHECKPOINT
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {name: torch.from_numpy(np.array(getattr(model, name), dtype=np.float32)) for name in ARRAYS}
    torch.save({**state, "active_sh_degree": model.active_sh_degree}, path)
    return path
