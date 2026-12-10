import numpy as np
import pytest
import torch

from cupheight import PROJECT_ROOT
from cupheight.pulse import IRFParams, binned_pulse, kernel_cdf

CALIB = PROJECT_ROOT / "models" / "sensor_calib.npz"
needs_calib = pytest.mark.skipif(not CALIB.exists(), reason="run scripts/01_eda.py first")


def test_pulse_kernel_cdf_monotone_and_box_area():
    p = IRFParams().tensor()
    x = torch.linspace(-5, 15, 2001, dtype=torch.float64)
    F = kernel_cdf(x, p)
    assert torch.all(torch.diff(F) >= -1e-12)
    assert F[0] < 1e-6 and abs(F[-1] - 1) < 1e-6
    # bin-integrated pulse area equals the box width (unit height)
    h = binned_pulse(torch.tensor([3.0], dtype=torch.float64), 30, p)
    assert abs(float(h.sum()) - IRFParams().width) < 1e-3


def test_binned_pulse_shift_equivariance():
    p = IRFParams().tensor()
    a = binned_pulse(torch.tensor([4.0], dtype=torch.float64), 20, p)[0]
    b = binned_pulse(torch.tensor([5.0], dtype=torch.float64), 20, p)[0]
    np.testing.assert_allclose(a[:-1].numpy(), b[1:].numpy(), atol=1e-9)


@needs_calib
def test_empty_scene_reproduces_background_and_cup_adds_early_signal():
    from cupheight.calib import SensorCalib
    from cupheight.forward_model import CupForwardModel, Nuisance

    cal = SensorCalib.load(CALIB)
    fm = CupForwardModel(cal, device="cpu", dtype=torch.float64, n_sub=6)
    nu = Nuisance().double()
    with torch.no_grad():
        empty = fm(torch.tensor([[1e4, 0.0, 99.0]]), nu)[0]
        cup = fm(torch.tensor([[0.0, 0.0, 99.0]]), nu)[0]
        tall = fm(torch.tensor([[0.0, 0.0, 140.0]]), nu)[0]
    torch.testing.assert_close(empty, fm.bg_sig)
    # a taller cup moves the earliest return of the centre-adjacent zones earlier
    def first_rise(h):
        return int(torch.argmax((h > 0.1 * h.max()).double()))
    assert first_rise(tall[3, 1]) < first_rise(cup[3, 1]) <= first_rise(empty[3, 1])


@needs_calib
def test_forward_model_is_smooth_in_position():
    from cupheight.calib import SensorCalib
    from cupheight.forward_model import CupForwardModel, Nuisance

    cal = SensorCalib.load(CALIB)
    fm = CupForwardModel(cal, device="cpu", dtype=torch.float64, n_sub=8)
    nu = Nuisance().double()
    xs = torch.linspace(-2.0, 2.0, 21, dtype=torch.float64)
    with torch.no_grad():
        tot = torch.stack([fm(torch.tensor([[float(x), -20.0, 99.0]], dtype=torch.float64), nu)[0, 2, 2].sum()
                           for x in xs])
    d2 = torch.diff(tot, 2).abs().max()
    d1 = torch.diff(tot).abs().max()
    assert d2 < 0.5 * d1 + 1e-6  # no step discontinuities from ray classification


@needs_calib
def test_glass_model_empty_scene_and_meridian_glints():
    from cupheight.calib import SensorCalib
    from cupheight.glass_model import GlassForwardModel

    cal = SensorCalib.load(CALIB)
    fm = GlassForwardModel(cal, device="cpu", dtype=torch.float64, n_sub=12)
    nu = fm.new_nuisance().double()
    with torch.no_grad():
        empty = fm(torch.tensor([[1e4, 0.0, 103.0]]), nu)[0]
        comps = fm.components(torch.tensor([[0.0, -35.0, 103.0]], dtype=torch.float64), nu)
    torch.testing.assert_close(empty, fm.bg_sig)
    g = comps["glint"][0].sum(-1)
    lit = torch.nonzero(g > 0.2 * g.max())
    # cup displaced along -y (rows): glints lie on the column line through nadir and the cup axis
    assert len(lit) <= 8
    assert set(lit[:, 0].tolist()) <= {0, 4, 5}  # near and far side of the rim only
    assert (lit[:, 1].double() - 3.5).abs().max() <= 1.5
