"""Qt-free side-view cross-section geometry (sensor, zone rays, iso-range arcs, detected surfaces)."""

from __future__ import annotations

import numpy as np

from ..geometry import zone_center_dirs, zone_tan_edges
from .pipeline import PipelineResult


def cross_section(res: PipelineResult, frame: int, axis: str, index: int) -> dict:
    """Geometry of the zones along one row (``axis="row"``) or column through the sensor.

    Coordinates: ``x`` = lateral offset from the sensor nadir (mm, along the varying zone index), ``y`` =
    height above the tray (mm); the sensor sits at ``(0, D)``. Tray tilt is ignored, as in FSB.
    Each fitted zone's earliest surface is placed at its slant range along the zone-centre ray, so its
    ``y`` equals the zone's ``H_z``.
    """
    cal = res.calib
    R, C = cal.far_mask.shape
    D = cal.tray_depth_mm
    dirs = zone_center_dirs(R, C, cal.fov_deg)
    if axis == "row":
        lat_edges, other = zone_tan_edges(C, cal.fov_deg), zone_tan_edges(R, cal.fov_deg)
        zones = [(index, k) for k in range(C)]
        lat_i = 0
    else:
        lat_edges, other = zone_tan_edges(R, cal.fov_deg), zone_tan_edges(C, cal.fov_deg)
        zones = [(k, index) for k in range(R)]
        lat_i = 1
    fixed = 0.5 * (other[index] + other[index + 1])
    centres = 0.5 * (lat_edges[:-1] + lat_edges[1:])

    points = []
    for k, (r, c) in enumerate(zones):
        z = res.zone_fit(frame, r, c)
        if z is None:
            continue
        d = dirs[r, c]
        rng = float(z["range_mm"])
        points.append({"k": k, "row": r, "col": c, "x": d[lat_i] * rng, "y": D - d[2] * rng, "range": rng,
                       "cos": float(d[2]), "valid": bool(z["valid"]), "fate": int(res.fate[frame, r, c]),
                       "H_z": float(z["H_z"])})

    tans = np.linspace(lat_edges[0], lat_edges[-1], 81)
    dd = np.stack([tans, np.full_like(tans, fixed), np.ones_like(tans)], -1)
    dd /= np.linalg.norm(dd, axis=-1, keepdims=True)
    arcs = []
    for b in range(res.rec.hist.shape[-1] + 1):
        rng = float(cal.range_from_onset(b))
        x, y = dd[:, 0] * rng, D - dd[:, 2] * rng
        if y.max() < -30 or rng <= 0:
            continue
        arcs.append((b, x, y))
    return {"D": D, "zones": zones, "edge_x": lat_edges * D, "centre_x": centres * D, "points": points,
            "arcs": arcs, "fixed_tan": float(fixed)}
