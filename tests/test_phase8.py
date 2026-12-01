"""Offline tests of Phase 8 (no network, seconds on a CPU).

    python -m pytest -q tests/test_phase8.py
"""
import importlib.util

import numpy as np
import pandas as pd
import pytest

from extremes import contingency, phase4, tailcorr


def _script(name):
    spec = importlib.util.spec_from_file_location(name, f"scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _smooth_model(seed=0):
    rng = np.random.default_rng(seed)
    J, K, Y, X = 60, 8, 4, 5
    O = rng.normal(290, 3, (J, K, Y, X))
    H = 290 + 0.5 * (O - 290) + rng.normal(0, 0.5, O.shape)
    F = 290 + 0.5 * rng.normal(0, 3, (K, Y, X))
    return F, H, O


# ------------------------------------------------------------------ tailcorr refactor
def test_correct_default_equals_phase7_formula():
    """mapping() + blend() with the default bands = the Phase 7 per-day loop."""
    F, H, O = _smooth_model()
    new = tailcorr.correct(F, H, O)
    qm, tail = np.array(F, float), np.array(F, float)
    for s in range(0, F.shape[0], 4):
        sl = slice(s, s + 4)
        Qh, Qo, n = tailcorr.fit(H[:, sl], O[:, sl])
        good = n >= tailcorr.MIN_SAMPLES
        mapped = tailcorr.interp_along(F[sl], Qh, Qo, "shift")
        lev = tailcorr.interp_along(F[sl], Qh, np.broadcast_to(tailcorr.LEVELS[:, None, None], Qh.shape), "clip")
        w = tailcorr.tail_weight(lev)
        qm[sl] = np.where(good[None], mapped, F[sl])
        tail[sl] = np.where(good[None], F[sl] + w * (mapped - F[sl]), F[sl])
    np.testing.assert_allclose(new["QM"], qm)
    np.testing.assert_allclose(new["TailQM"], tail)


def test_wider_band_corrects_more_values():
    F, H, O = _smooth_model(1)
    m = tailcorr.mapping(F, H, O)
    narrow = tailcorr.blend(F, m, upper_band=(0.95, 0.99), lower_band=(0.05, 0.01))
    wide = tailcorr.blend(F, m, upper_band=(0.70, 0.90), lower_band=(0.30, 0.10))
    assert (narrow != F).sum() < (wide != F).sum()
    # full weight everywhere = plain QM
    full = tailcorr.blend(F, m, upper_band=(0.0, 1e-9), lower_band=(1.0, 1.0 - 1e-9))
    np.testing.assert_allclose(full, np.where(m["good"], m["mapped"], F))


def test_tail_weight_custom_band():
    p = np.array([0.5, 0.9, 0.945, 0.99, 0.1, 0.055, 0.01])
    w = tailcorr.tail_weight(p, upper_band=(0.90, 0.99), lower_band=(0.10, 0.01))
    np.testing.assert_allclose(w, [0, 0, 0.5, 1, 0, 0.5, 1])


# ------------------------------------------------------------------ paths and labels
def test_hindcast_paths_r0_unchanged_and_model_folder():
    t = pd.Timestamp("2019-07-01")
    assert phase4.hindcast_path("heat-004", t) == phase4.HINDCASTS / "heat-004" / "2019070100.nc"
    assert phase4.hindcast_path("heat-004", t, "R1").parent.parent.name == "hindcasts_R1"


def test_band_tag_default_is_empty():
    m = _script("71_tail_correction")
    assert m.band_tag(tailcorr.UPPER, tailcorr.LOWER, tailcorr.UPPER) == ""
    assert m.band_tag((0.9, 0.99), (0.1, 0.01), (0.9, 0.99)) == "_u90-99_l10-01"
    assert m.band_tag((0.9, 0.99), (0.1, 0.01), (0.95, 0.99)).endswith("_w95-99")


def test_crossval_helpers():
    m = _script("76_tailqm_crossval")
    assert m.parse_band("85-95") == ((0.85, 0.95), (0.15, 0.05))
    assert m.calendar_gap(pd.Timestamp("2017-12-30"), pd.Timestamp("2019-01-03")) == 4


# ------------------------------------------------------------------ contingency
def test_counts_four_cases():
    thr = np.full(4, 30.0)
    obs = np.array([31.0, 31.0, 29.0, 29.0])
    fc = np.array([30.5, 29.0, 31.0, 28.0])               # hit, miss, false alarm, correct no
    c = contingency.counts(fc, obs, thr, np.ones(4, bool), "heat")
    assert (c["hits"], c["misses"], c["false_alarms"], c["n"]) == (1, 1, 1, 4)
    s = contingency.scores(c)
    assert s["pod"] == 0.5 and s["precision"] == 0.5 and s["freq_bias"] == 1.0
    assert s["csi"] == pytest.approx(1 / 3)
    assert s["mean_ie"] == pytest.approx(((30.5 - 31) + (29 - 31)) / 2)
    cold = contingency.counts(-fc, -obs, -thr, np.ones(4, bool), "cold")  # mirrored = same counts
    assert (cold["hits"], cold["misses"], cold["false_alarms"]) == (1, 1, 1)


def test_bootstrap_diff_identical_labels_is_zero():
    rows = [dict(label=l, event_id=e, n=100, hits=h, misses=5, false_alarms=3, sum_ie=-1.0, sq_err=10.0)
            for l in ("A", "B") for e, h in (("e1", 10), ("e2", 20), ("e3", 5))]
    r = contingency.bootstrap_diff(pd.DataFrame(rows), "A", "B", B=200)
    assert r["diff"] == 0 and r["ci_low"] == 0 and r["ci_high"] == 0 and not r["consistent"]
