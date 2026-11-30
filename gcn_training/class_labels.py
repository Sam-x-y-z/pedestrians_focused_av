"""Validate integer class IDs and resolve the classifier width."""

import numpy as np


def resolve_num_classes(labels, requested=None):
    if labels.ndim != 1 or not labels.size or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Expected a nonempty one-dimensional array of integer class IDs")
    if labels.min() < 0:
        raise ValueError("Class IDs must be nonnegative")
    required = int(labels.max()) + 1
    if requested is None:
        return required
    if requested < required:
        raise ValueError(f"--num_classes must be at least {required} for these labels")
    return requested
