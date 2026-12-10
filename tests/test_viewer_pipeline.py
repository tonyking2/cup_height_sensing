import numpy as np
import pytest

from cupheight import RECORDINGS_DIR
from cupheight.fsb import FSBEstimator
from cupheight.io import load_recording, load_recording_file
from cupheight.presence import PresenceDetector
from cupheight.tracking import upper_quantile_track
from cupheight.viewer.explain import frame_steps, headline, info_html, zone_html
from cupheight.viewer.pipeline import (FATE_CLUSTER, FATE_TOP, ReferenceCache, ViewerSettings, load_any,
                                       run_pipeline)
from cupheight.viewer.xsection import cross_section

pytestmark = pytest.mark.skipif(not (RECORDINGS_DIR / "paper_static_00.h5").exists(), reason="recordings missing")


@pytest.fixture(scope="module")
def cache():
    return ReferenceCache()


def test_load_recording_file_matches_cached_loader():
    a = load_recording_file(RECORDINGS_DIR / "glass_static_00.h5")
    b = load_recording("glass_static_00.h5")
    np.testing.assert_array_equal(a.hist, b.hist)
    assert a.sha256 == b.sha256 and a.label_height_mm == 103


def test_pipeline_matches_library_estimators(cache):
    rec = load_any(RECORDINGS_DIR / "glass_motion_00.h5")
    res = run_pipeline(rec, ViewerSettings(), cache)
    refs = res.refs.recs
    est = FSBEstimator(res.calib, res.settings.fsb)
    est.fit_empty_stats(refs)
    d = est.predict(rec)
    d["present"] = d["present"] & PresenceDetector(res.calib, refs).predict(rec)["occupied"].to_numpy()
    d["H_hat"] = np.where(d["present"], d["H_fit"], 0.0)
    ref = upper_quantile_track(d)
    np.testing.assert_allclose(res.frames["H_uq"], ref["H_uq"], equal_nan=True)
    # the highest zone is in the cluster and the cluster median is the frame height
    f = int(np.nanargmax(res.frames["support"]))
    members = res.hz_map[f][(res.fate[f] == FATE_CLUSTER) | (res.fate[f] == FATE_TOP)]
    assert (res.fate[f] == FATE_TOP).sum() == 1
    assert np.median(members) == pytest.approx(res.frames.loc[f, "H_fit"])


def test_zone_fit_diagnostics_consistent(cache):
    res = run_pipeline(load_any(RECORDINGS_DIR / "paper_static_00.h5"), ViewerSettings(), cache)
    zf = res.zone_fits
    assert (zf["valid"] == (zf["ok_amp"] & zf["ok_onset"] & zf["ok_height"])).all()
    z = zf[zf["valid"]].iloc[0]
    c = res.zone_curves(int(z["frame"]), int(z["row"]), int(z["col"]))
    # weighted chi^2 recomputed from the decomposition equals the fit's chi^2
    w = 1.0 / c["sigma"] ** 2
    assert (w * c["residual"] ** 2).sum() == pytest.approx(z["chi2"], rel=1e-6)


def test_empty_file_excluded_from_its_own_references(cache):
    res = run_pipeline(load_any(RECORDINGS_DIR / "base_black_00.h5"), ViewerSettings(), cache)
    assert res.refs.excluded == ["base_black_00"] and res.refs.names == ["base_black_01"]
    assert not res.frames["uq_present"].any()
    assert res.summary["false_positive_frac"] == 0.0


def test_settings_diff_lists_changed_parameters():
    s = ViewerSettings()
    assert s.differs_from_report() == []
    s.fsb.agree_mm = 4.0
    s.temporal.uq_q = 0.5
    assert s.differs_from_report() == ["fsb.agree_mm", "temporal.uq_q"]


def test_walkthrough_and_cross_section_follow_the_result(cache):
    res = run_pipeline(load_any(RECORDINGS_DIR / "glass_static_00.h5"), ViewerSettings(), cache)
    f = int(np.flatnonzero(res.frames["uq_present"])[0])
    steps = frame_steps(res, f)
    assert [st["ok"] for st in steps[:6]] == [True] * 6
    assert f"{res.frames.loc[f, 'H_out']:.1f} mm" in headline(res, f)[0]
    r, c = int(res.frames.loc[f, "top_row"]), int(res.frames.loc[f, "top_col"])
    xs = cross_section(res, f, "row", r)
    pt = next(p for p in xs["points"] if p["col"] == c)
    assert pt["y"] == pytest.approx(res.hz_map[f, r, c], abs=1e-6)
    assert "Zone" in zone_html(res, f, r, c) and "Empty-scene references" in info_html(res)
