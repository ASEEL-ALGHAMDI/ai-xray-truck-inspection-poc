"""Backward-compatibility shim. Re-exports LocateEngine as VisionAdapter."""
from .locate_engine import LocateEngine, LocateResult, VisionAdapter

__all__ = ["LocateEngine", "LocateResult", "VisionAdapter"]
