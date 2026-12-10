import numpy as np
import pandas as pd
import torch

from cupheight.baselines import cfd_edge
from cupheight.evaluate import height_metrics, negative_control
from cupheight.pulse import IRFParams, binned_pulse
from cupheight.tracking import kalman_track, settled_estimate


def test_cfd_edge_tracks_subbin_shift():
    p = IRFParams().tensor()
    on = torch.tensor([5.0, 5.4], dtype=torch.float64)
    h = 80 * binned_pulse(on, 18, p).numpy()
    e = cfd_edge(h, 0.3)
    assert abs((e[1] - e[0]) - 0.4) < 0.1


def _frames(H, present=None, t=None):
    n = len(H)
    return pd.DataFrame({"recording": "r", "frame": np.arange(n), "t": t if t is not None else np.arange(n) / 15,
                         "H_hat": H, "present": np.ones(n, bool) if present is None else present,
                         "sigma_H": np.full(n, 0.5)})


def test_kalman_rejects_outlier_and_resets_when_absent():
    H = np.full(30, 99.0)
    H[10] = 160.0
    pres = np.ones(30, bool)
    pres[20:] = False
    out = kalman_track(_frames(H, pres))
    assert out["kf_rejected"].iloc[10]
    assert abs(out["H_kf"].iloc[15] - 99.0) < 0.5
    assert (out["H_kf"].iloc[20:] == 0).all()


def test_settled_abstains_when_spread_is_large():
    H = np.r_[np.full(15, 99.0), 99 + 20 * np.sin(np.arange(15))]
    out = settled_estimate(_frames(H), pos_cols=None)
    assert np.isfinite(out["H_settled"].iloc[14])
    assert np.isnan(out["H_settled"].iloc[-1])


def test_metrics_bias_and_false_positive_rate():
    cup = _frames(np.array([100.0, 102.0, 98.0, 104.0])).assign(label_height_mm=99.0)
    empty = _frames(np.array([0.0, 50.0])).assign(recording="e", label_height_mm=0.0,
                                                   present=[False, True])
    m = height_metrics(cup)
    assert abs(m["bias"] - 2.0) < 1e-9 and abs(m["mae"] - 2.5) < 1e-9
    assert negative_control(pd.concat([cup, empty]))["empty_false_positive_rate"] == 0.5


def test_upper_quantile_track_ignores_low_outliers():
    from cupheight.tracking import upper_quantile_track

    H = np.full(30, 103.0)
    H[::3] = 70.0  # missed glints read low
    out = upper_quantile_track(_frames(H), window_s=1.0, q=0.75)
    assert abs(np.nanmedian(out["H_uq"].iloc[10:]) - 103.0) < 1e-6


def test_two_pulse_recovers_weak_early_glint_over_tray():
    from cupheight.calib import NoiseModel
    from cupheight.fsb import fit_two_pulse

    p = IRFParams(width=7.1, w_narrow=0.38, sigma_narrow=0.24, sigma_tail=0.5, tau_tail=1.07).tensor()
    tray = 80 * binned_pulse(torch.tensor([7.1], dtype=torch.float64), 18, p)
    glint = 15 * binned_pulse(torch.tensor([4.4], dtype=torch.float64), 18, p)
    h = (1.5 * tray + glint - 0.5).repeat(4, 1)
    out = fit_two_pulse(h, p, NoiseModel(0.086, 3.5e-4, 0.003), torch.full((4,), 4.0, dtype=torch.float64),
                        torch.full((4,), 7.5, dtype=torch.float64), template=tray.repeat(4, 1))
    assert torch.allclose(out["s1"], torch.tensor(4.4, dtype=torch.float64), atol=0.05)
    assert torch.allclose(out["a1"], torch.tensor(15.0, dtype=torch.float64), rtol=0.1)
