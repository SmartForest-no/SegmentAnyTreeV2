"""Canopy-driven window placement ("canopy" layout): about 5x fewer windows than a regular 4 m grid.

  1. DTM = lowest z per 2 m cell (empty cells take the nearest filled cell).
  2. CHM = highest z per 0.5 m cell minus the DTM; cells with CHM > 0.5 m are canopy.
  3. Greedy cover: take the highest uncovered canopy cell, put a window centre there, mark every cell within
     r_eff = max(chm_bin, radius - overlap) of it as covered; repeat until all canopy cells are covered.

With the default overlap of 6 m every canopy cell lies within 6 m of a window centre, so each tree is seen well inside
at least one 12 m window. Areas with no canopy get no windows (their voxels stay class 0 = ground).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt


def min_z_dtm(xyz: np.ndarray, origin: np.ndarray, shape, bin_size: float) -> np.ndarray:
    ij = np.minimum(((xyz[:, :2] - origin) / bin_size).astype(np.int64), np.asarray(shape) - 1)
    flat = ij[:, 0] * shape[1] + ij[:, 1]
    dtm = np.full(shape[0] * shape[1], np.inf)
    np.minimum.at(dtm, flat, xyz[:, 2])
    dtm = dtm.reshape(shape)
    empty = np.isinf(dtm)
    if empty.any():
        dtm = dtm[tuple(distance_transform_edt(empty, return_distances=False, return_indices=True))]
    return dtm


def canopy_height_model(xyz: np.ndarray, dtm_bin: float = 2.0, chm_bin: float = 0.5):
    """Returns (chm (nx, ny), origin (2,)) on a chm_bin raster anchored at the XY minimum."""
    xyz = np.asarray(xyz, dtype=np.float64)
    origin = xyz[:, :2].min(0)
    ext = xyz[:, :2].max(0) - origin
    dshape = tuple(np.maximum(1, np.ceil(ext / dtm_bin).astype(int)))
    cshape = tuple(np.maximum(1, np.ceil(ext / chm_bin).astype(int)))
    dtm = min_z_dtm(xyz, origin, dshape, dtm_bin)
    ij = np.minimum(((xyz[:, :2] - origin) / chm_bin).astype(np.int64), np.asarray(cshape) - 1)
    top = np.full(cshape[0] * cshape[1], -np.inf)
    np.maximum.at(top, ij[:, 0] * cshape[1] + ij[:, 1], xyz[:, 2])
    top = top.reshape(cshape)
    cx = np.minimum(((np.arange(cshape[0]) + 0.5) * chm_bin / dtm_bin).astype(int), dshape[0] - 1)
    cy = np.minimum(((np.arange(cshape[1]) + 0.5) * chm_bin / dtm_bin).astype(int), dshape[1] - 1)
    chm = top - dtm[np.ix_(cx, cy)]
    chm[np.isinf(top)] = 0.0
    return np.clip(chm, 0, None), origin


def canopy_centers(xyz: np.ndarray, radius: float = 12.0, overlap: float = 6.0, dtm_bin: float = 2.0,
                   chm_bin: float = 0.5, min_height: float = 0.5) -> np.ndarray:
    """Window centres (K, 2) float32 covering every canopy cell; empty (0, 2) if the scene has no canopy."""
    chm, origin = canopy_height_model(xyz, dtm_bin, chm_bin)
    nx, ny = chm.shape
    flat = np.flatnonzero((chm > min_height).ravel())
    if flat.size == 0:
        return np.zeros((0, 2), np.float32)
    # highest first; equal heights in raster order, so the result is deterministic
    flat = flat[np.argsort(-chm.ravel()[flat], kind="stable")]
    eff = max(chm_bin, radius - overlap)
    rc = int(np.ceil(eff / chm_bin))
    oy, ox = np.ogrid[-rc:rc + 1, -rc:rc + 1]
    disk = (ox ** 2 + oy ** 2) * chm_bin ** 2 <= eff ** 2
    covered = np.zeros((nx, ny), bool)
    out = []
    for f in flat:
        ix, iy = divmod(int(f), ny)
        if covered[ix, iy]:
            continue
        out.append((origin[0] + (ix + 0.5) * chm_bin, origin[1] + (iy + 0.5) * chm_bin))
        x0, x1, y0, y1 = max(0, ix - rc), min(nx, ix + rc + 1), max(0, iy - rc), min(ny, iy + rc + 1)
        covered[x0:x1, y0:y1] |= disk[x0 - ix + rc:x1 - ix + rc, y0 - iy + rc:y1 - iy + rc]
    return np.asarray(out, np.float32)
