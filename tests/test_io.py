import numpy as np
import pytest

from cupheight import RECORDINGS_DIR
from cupheight.io import decode_cnh, load_recording


def test_decode_cnh_varying_scalers():
    raw = np.array([1024, 3, -2, 1 << 20], dtype=np.int32)
    scaler = np.array([10, 0, 1, 20], dtype=np.int8)
    np.testing.assert_allclose(decode_cnh(raw, scaler), [1.0, 3.0, -1.0, 1.0])


@pytest.mark.skipif(not (RECORDINGS_DIR / "base_black_00.h5").exists(), reason="recordings missing")
def test_load_recording_shapes_and_validity():
    rec = load_recording("base_black_00.h5", use_cache=False)
    n, r, c, b = rec.hist.shape
    assert (r, c, b) == (rec.config["ranging"]["rows"], rec.config["ranging"]["cols"], rec.config["cnh"]["num_bins"])
    assert rec.distance.shape == (n, r, c, rec.config["ranging"]["targets_per_zone"])
    assert np.all(np.diff(rec.sequence) == 1)
    assert rec.valid.mean() > 0.95
    assert rec.label_height_mm == 0
    # CNH is ambient-subtracted: empty early bins hover around zero, not around the ambient level
    assert abs(np.median(rec.hist[:, 2:5, 2:6, :4])) < 1.5
