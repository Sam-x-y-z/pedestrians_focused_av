"""Keep each pedestrian and its synthetic variants on one side of a split."""

import numpy as np
from torch.utils.data import Subset


def split_dataset(dataset, data_dir, train_fraction=0.8, split=None):
    groups_file = data_dir / "groups.npy"
    if not groups_file.is_file():
        raise ValueError(f"{groups_file} is missing; regenerate the dataset to recover pedestrian IDs")
    groups = np.load(groups_file)
    original_file = data_dir / "is_original.npy"
    original = np.load(original_file) if original_file.is_file() else np.ones(len(dataset), dtype=bool)
    if (groups.shape != (len(dataset),) or groups.dtype.kind != "U"
            or original.shape != groups.shape or original.dtype.kind != "b"):
        raise ValueError("Invalid pedestrian group metadata")
    if np.any(groups[original] == "") or not np.isin(groups[~original], np.append(groups[original], "")).all():
        raise ValueError("Original and synthetic clips must have a known pedestrian group")
    unique = np.unique(groups[original])
    if split is None:
        if not 0 < train_fraction < 1 or len(unique) < 2:
            raise ValueError("A split needs at least two pedestrians and a train fraction between 0 and 1")
        shuffled = np.random.default_rng(42).permutation(unique)
        cut = min(len(unique) - 1, max(1, int(train_fraction * len(unique))))
        split = {"train": shuffled[:cut].tolist(), "val": shuffled[cut:].tolist()}
    train, val = set(split["train"]), set(split["val"])
    if not train or not val or train & val or train | val != set(unique):
        raise ValueError("Dataset pedestrian groups do not match the checkpoint split")
    train_indices = np.flatnonzero(np.isin(groups, list(train)) | (groups == ""))
    val_indices = np.flatnonzero(original & np.isin(groups, list(val)))
    return Subset(dataset, train_indices.tolist()), Subset(dataset, val_indices.tolist()), split
