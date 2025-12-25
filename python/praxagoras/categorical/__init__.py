"""Categorical completion and aperture selection."""

from praxagoras.categorical.completion import (
    CategoricalCompletion,
    CompletionState,
)
from praxagoras.categorical.aperture import (
    CategoricalAperture,
    ApertureSelector,
)
from praxagoras.categorical.mimicry import (
    CategoricalMimicry,
    MimicryDetector,
)

__all__ = [
    "CategoricalCompletion",
    "CompletionState",
    "CategoricalAperture",
    "ApertureSelector",
    "CategoricalMimicry",
    "MimicryDetector",
]

