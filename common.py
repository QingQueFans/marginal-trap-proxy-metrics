#!/usr/bin/env python3
"""数据加载。占位 predictor_check 的最小接口（只保留 load()）。"""
from __future__ import annotations
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent
DATA = REPO / "data"

H5_MAIN = DATA / "imle_test_data_20260814_144816.hdf5"
H5_SECOND = DATA / "joint_trajectory_dataset.hdf5"


def load():
    """主数据集：48 条 Franka 示教，52 帧/条，7 关节（已 z-score 归一化前的原始角度）。"""
    import h5py
    with h5py.File(H5_MAIN, "r") as f:
        names = sorted(f["data"].keys())
        J = np.array([f["data"][k]["trajectory"][:] for k in names])
        styles = [str(f["data"][k].attrs["style"]) for k in names]
    return J.astype(np.float64), styles


def load_second():
    """第二数据集：72 条，16 帧/条。"""
    import h5py
    with h5py.File(H5_SECOND, "r") as f:
        keys = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))
        J = np.stack([f["data"][k]["trajectory"][()] for k in keys])
    return J.astype(np.float64)
