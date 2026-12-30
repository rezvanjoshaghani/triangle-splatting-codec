"""Post-training codec for Triangle Splatting: geometry first, then appearance on an octree of the decoded triangles."""

from .codec import decode, encode, read_header
from .model import TriangleModel, load_model, save_model

__version__ = "1.0.0"
__all__ = ["TriangleModel", "decode", "encode", "load_model", "read_header", "save_model"]
