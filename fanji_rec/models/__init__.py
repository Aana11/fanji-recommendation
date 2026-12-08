"""GPU/CPU training models for Fanji Recommendation Core 3.0 (training-only; not imported at serving time)."""

from .trainers import ALSPlusModel, EDLAEModel, MultVAEPlusModel

__all__ = ["EDLAEModel", "ALSPlusModel", "MultVAEPlusModel"]
