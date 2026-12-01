"""Phase 8: yes/no verification of record forecasts, counting false alarms too.

Hit rate and intensity error are measured only where a record HAPPENED, so a method
that pushes every forecast outward can only look better on them (the forecaster's
dilemma, Lerch et al. 2017). Here every land cell-time is one of four cases, with the
same 1979-2015 monthly threshold for the forecast and for ERA5:

                        ERA5 breaks the record   ERA5 does not
  forecast breaks it    hit                      false alarm
  forecast does not     miss                     correct "no"

  hit rate (POD)   = hits / (hits + misses)
  precision        = hits / (hits + false alarms)     share of forecast records that happened
  frequency bias   = (hits + false alarms) / (hits + misses)   1 = as many records as observed
  CSI              = hits / (hits + misses + false alarms)     misses and false alarms count equally
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray

KINDS = ("heat", "cold", "wind")
SIGN = {"heat": 1.0, "cold": -1.0, "wind": 1.0}
TH_VAR = {"heat": "t2m_max", "cold": "t2m_min", "wind": "wind_max"}
T2M, U, V = "2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind"
COUNT_COLS = ["n", "hits", "misses", "false_alarms", "sum_ie", "sq_err"]


def field(ds: xarray.Dataset, which: str, kind: str) -> xarray.DataArray:
    """'forecast' or 'truth' 2 m temperature (heat, cold) or 10 m wind speed (wind)."""
    if kind in ("heat", "cold"):
        return ds[f"{which}_{T2M}"]
    return np.hypot(ds[f"{which}_{U}"], ds[f"{which}_{V}"])


def thresholds_on(th: xarray.Dataset, kind: str, like: xarray.DataArray) -> xarray.DataArray:
    """The monthly threshold of every (time, lat, lon) of `like`."""
    t = th[TH_VAR[kind]].sel(month=like.time.dt.month)
    return t.sel(lat=like.lat, lon=like.lon)


def counts(fc: np.ndarray, obs: np.ndarray, thr: np.ndarray, mask: np.ndarray, kind: str) -> dict:
    """Contingency counts and the intensity error on observed records, over all
    elements where `mask` is True and both values are finite. Arrays broadcast."""
    s = SIGN[kind]
    ok = mask & np.isfinite(fc) & np.isfinite(obs) & np.isfinite(thr)
    f_yes = (s * (fc - thr) > 0) & ok
    o_yes = (s * (obs - thr) > 0) & ok
    ie = np.where(o_yes, s * (fc - obs), 0.0)
    return dict(n=int(ok.sum()), hits=int((f_yes & o_yes).sum()), misses=int((~f_yes & o_yes).sum()),
                false_alarms=int((f_yes & ~o_yes).sum()), sum_ie=float(ie.sum()),
                sq_err=float(np.where(ok, (fc - obs) ** 2, 0.0).sum()))


def scores(c) -> dict:
    """Scores from summed counts (a dict or a DataFrame row / Series)."""
    h, m, f = float(c["hits"]), float(c["misses"]), float(c["false_alarms"])
    n = float(c["n"])
    nan = float("nan")
    return dict(pod=h / (h + m) if h + m else nan, precision=h / (h + f) if h + f else nan,
                freq_bias=(h + f) / (h + m) if h + m else nan, csi=h / (h + m + f) if h + m + f else nan,
                mean_ie=float(c["sum_ie"]) / (h + m) if h + m else nan,
                rmse=float(np.sqrt(float(c["sq_err"]) / n)) if n else nan,
                fa_per_1000=1000 * f / n if n else nan)


def summarise(t: pd.DataFrame, by: list) -> pd.DataFrame:
    """Sum the counts of a per-forecast table over `by` and add the scores."""
    g = t.groupby(by)[COUNT_COLS].sum().reset_index()
    return pd.concat([g, pd.DataFrame([scores(r) for _, r in g.iterrows()], index=g.index)], axis=1)


def bootstrap_diff(t: pd.DataFrame, a: str, b: str, score: str = "csi", cluster: str = "event_id",
                   B: int = 2000, seed: int = 0) -> dict:
    """score(a) - score(b) from counts pooled over clusters, with a 95% range from
    resampling whole clusters (events). t: rows with label, cluster column and the counts
    (several rows per cluster are summed)."""
    A = t[t.label == a].groupby(cluster)[COUNT_COLS].sum()
    Bt = t[t.label == b].groupby(cluster)[COUNT_COLS].sum()
    ids = A.index.intersection(Bt.index)
    A, Bt = A.loc[ids].to_numpy(float), Bt.loc[ids].to_numpy(float)

    def sc(x):
        return scores(dict(zip(COUNT_COLS, x)))[score]
    est = sc(A.sum(0)) - sc(Bt.sum(0))
    rng = np.random.default_rng(seed)
    E = len(ids)
    boot = np.empty(B)
    for k in range(B):
        i = rng.integers(0, E, E)
        boot[k] = sc(A[i].sum(0)) - sc(Bt[i].sum(0))
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return dict(diff=est, ci_low=lo, ci_high=hi, consistent=bool(lo > 0 or hi < 0), n_clusters=E)
