#!/usr/bin/env python3
"""Data loading. Minimal interface of the original predictor_check (load() only)."""
from __future__ import annotations
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent
DATA = REPO / "data"

H5_MAIN = DATA / "imle_test_data_20260814_144816.hdf5"
H5_SECOND = DATA / "joint_trajectory_dataset.hdf5"


def load():
    """Main dataset: 48 Franka demonstrations, 52 frames each, 7 joints (raw angles before z-score normalization)."""
    import h5py
    with h5py.File(H5_MAIN, "r") as f:
        names = sorted(f["data"].keys())
        J = np.array([f["data"][k]["trajectory"][:] for k in names])
        styles = [str(f["data"][k].attrs["style"]) for k in names]
    return J.astype(np.float64), styles


def load_second():
    """Second dataset: 72 demonstrations, 16 frames each."""
    import h5py
    with h5py.File(H5_SECOND, "r") as f:
        keys = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))
        J = np.stack([f["data"][k]["trajectory"][()] for k in keys])
    return J.astype(np.float64)
