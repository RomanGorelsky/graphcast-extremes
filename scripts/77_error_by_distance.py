"""Phase 8 (e) (Mac, a few minutes, no GPU): forecast error on ALL land cell-times of the
event boxes, grouped by how close reality came to the record.

The intensity error of 33_verify.py is measured only where a record happened, which
favours forecasts that run hot; an average over all cells favours smooth, mild
forecasts. Here every land cell-time of each event box over the whole 10-day forecast
is put in a group by its observed distance to the record threshold,
    dist = s * (ERA5 - threshold)       (s = -1 for cold; > 0 = a record)
    groups: <= -10, (-10, -5], (-5, -2], (-2, 0], > 0 (record)   [K or m/s]
and, per label and group, the error s * (forecast - ERA5) is summarised:
    mean error (< 0 = too mild), mean absolute error, RMSE, number of cell-times,
plus the change of the mean absolute error against the base label with a 95% range
from resampling whole events and the number of events where it got worse.

Forecast folders by label as in 75_full_window.py (R0 -> phase3/forecasts, R1..R5 ->
phase6/forecasts_<label>, anything else -> phase4/forecasts_<label>).

    EXTREMES_SET=ext python scripts/77_error_by_distance.py --labels R0 TailQM TailQM_u95-99_l05-01 R1 R1+TailQM

Writes results/.../phase8/error_by_distance_counts<tag>.csv (one row per label, event,
start, group), error_by_distance_summary<tag>.csv and error_by_distance_vs_<base><tag>.csv.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray

from extremes import contingency, paths, phase1, phase3, phase4

OUT = paths.set_dir("phase8")
EDGES = [-np.inf, -10.0, -5.0, -2.0, 0.0, np.inf]
GROUPS = ["<=-10", "-10..-5", "-5..-2", "-2..0", "record"]


def forecast_dir(label: str, overrides: dict) -> Path:
    if label in overrides:
        return Path(overrides[label])
    if label == "R0":
        return phase3.FORECASTS
    if re.fullmatch(r"R\d", label):
        return paths.set_dir("phase6") / f"forecasts_{label}"
    return phase4.OUT / f"forecasts_{label}"


def group_sums(err: np.ndarray, dist: np.ndarray, ok: np.ndarray) -> list[dict]:
    out = []
    for g, lo, hi in zip(GROUPS, EDGES[:-1], EDGES[1:]):
        sel = ok & (dist > lo) & (dist <= hi) if g != "record" else ok & (dist > 0)
        e = err[sel]
        out.append(dict(group=g, n=int(e.size), sum_err=float(e.sum()), sum_abs=float(np.abs(e).sum()),
                        sum_sq=float((e ** 2).sum())))
    e = err[ok]
    out.append(dict(group="all", n=int(e.size), sum_err=float(e.sum()), sum_abs=float(np.abs(e).sum()),
                    sum_sq=float((e ** 2).sum())))
    return out


def summarise(t: pd.DataFrame, by: list) -> pd.DataFrame:
    g = t.groupby(by)[["n", "sum_err", "sum_abs", "sum_sq"]].sum().reset_index()
    n = g.n.where(g.n > 0)
    return g.assign(mean_err=g.sum_err / n, mae=g.sum_abs / n, rmse=np.sqrt(g.sum_sq / n))


def bootstrap_mae(t: pd.DataFrame, a: str, b: str, B: int, seed: int = 0) -> dict:
    """MAE(a) - MAE(b) pooled over events, 95% range from resampling whole events,
    events where it got worse (larger MAE)."""
    A = t[t.label == a].groupby("event_id")[["n", "sum_abs"]].sum()
    Bt = t[t.label == b].groupby("event_id")[["n", "sum_abs"]].sum()
    ids = A.index.intersection(Bt.index)
    A, Bt = A.loc[ids], Bt.loc[ids]
    keep = (A.n > 0).to_numpy()
    nA, sA = A.n.to_numpy(float)[keep], A.sum_abs.to_numpy(float)[keep]
    nB, sB = Bt.n.to_numpy(float)[keep], Bt.sum_abs.to_numpy(float)[keep]
    E = len(nA)
    if E == 0:
        return dict(diff=np.nan, ci_low=np.nan, ci_high=np.nan, consistent=False, events_worse=0, n_events=0)
    est = sA.sum() / nA.sum() - sB.sum() / nB.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, E, (B, E))
    boot = sA[idx].sum(1) / nA[idx].sum(1) - sB[idx].sum(1) / nB[idx].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    worse = int(((sA / nA) > (sB / nB)).sum())
    return dict(diff=est, ci_low=lo, ci_high=hi, consistent=bool(lo > 0 or hi < 0), events_worse=worse, n_events=E)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", default=["R0", "TailQM", "TailQM_u95-99_l05-01", "R1", "R1+TailQM"])
    ap.add_argument("--base", default="R0")
    ap.add_argument("--dir", nargs="*", default=[], metavar="LABEL=PATH")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.base not in a.labels:
        a.labels = [a.base] + a.labels
    overrides = dict(x.split("=", 1) for x in a.dir)
    dirs = {lab: forecast_dir(lab, overrides) for lab in a.labels}
    for lab, d in dirs.items():
        print(f"{lab:24s} {d}{'' if d.exists() else '   <- MISSING'}")
    if any(not d.exists() for d in dirs.values()):
        raise SystemExit("missing forecast folder(s)")

    th = xarray.load_dataset(phase1.thresholds_path())
    mask_all = th["analysis_mask"].astype(bool)
    rows = []
    for c in phase3.case_studies().itertuples():
        kind, s = c.kind, contingency.SIGN[c.kind]
        for d in phase3.LEADS_DAYS:
            name = phase3.forecast_path(c.event_id, d).name
            if not all((dirs[lab] / name).exists() for lab in a.labels):
                print(f"{name}: not available for every label - skipped")
                continue
            dist = ok_base = None
            for lab in a.labels:
                fc = xarray.load_dataset(dirs[lab] / name)
                f = contingency.field(fc, "forecast", kind).transpose("time", "lat", "lon")
                o = contingency.field(fc, "truth", kind).transpose("time", "lat", "lon")
                if dist is None:                      # the same cells and groups for every label
                    thr = contingency.thresholds_on(th, kind, o).transpose("time", "lat", "lon").values
                    m = mask_all.sel(lat=fc.lat, lon=fc.lon).transpose("lat", "lon").values[None]
                    dist = s * (o.values - thr)
                    ok_base = m & np.isfinite(dist)
                err = s * (f.values - o.values)
                ok = ok_base & np.isfinite(err)
                for r in group_sums(err, dist, ok):
                    rows.append(dict(label=lab, event_id=c.event_id, kind=kind, start_days=d, **r))
        print(f"{c.event_id}: done", flush=True)

    t = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / f"error_by_distance_counts{a.tag}.csv", index=False)
    s7 = summarise(t, ["label", "kind", "start_days", "group"])
    s7.to_csv(OUT / f"error_by_distance_summary{a.tag}.csv", index=False)

    order = GROUPS + ["all"]
    pd.set_option("display.width", 220)
    for kind in contingency.KINDS:
        x = s7[(s7.kind == kind) & s7.start_days.isin([1, 3, 7])]
        if x.empty:
            continue
        n0 = x[(x.label == a.base) & (x.start_days == 1)].set_index("group").n.reindex(order)
        print(f"\n=== {kind}: cell-times per group (start -1 d): {n0.to_dict()}")
        for val, what in (("mean_err", "mean error (< 0 = too mild)"), ("mae", "mean absolute error")):
            print(f"-- {what}")
            piv = x.pivot_table(index="label", columns=["start_days", "group"], values=val)
            piv = piv.reindex(index=a.labels, columns=pd.MultiIndex.from_product([[1, 3, 7], order]))
            print(piv.round(2).to_string())

    print(f"\n=== MAE change against {a.base} (< 0 = smaller error), 95% range from resampling events, events worse")
    br = []
    for (kind, d, g), x in t.groupby(["kind", "start_days", "group"]):
        for lab in a.labels:
            if lab == a.base:
                continue
            r = bootstrap_mae(x, lab, a.base, a.bootstrap)
            br.append(dict(kind=kind, start_days=d, group=g, label=lab, **r))
    b = pd.DataFrame(br)
    b.to_csv(OUT / f"error_by_distance_vs_{a.base}{a.tag}.csv", index=False)
    for (kind, lab), x in b[b.start_days.isin([1, 3, 7])].groupby(["kind", "label"]):
        cells = [f"{r.group}@-{r.start_days}d {r.diff:+.2f}{'*' if r.consistent else ' '}({r.events_worse}/{r.n_events})"
                 for r in x.sort_values(["start_days", "group"], key=lambda col: col.map(
                     {g: i for i, g in enumerate(order)}) if col.name == "group" else col).itertuples()]
        print(f"  {kind:4s} {lab:24s} " + "  ".join(cells))
    print("written:", OUT)


if __name__ == "__main__":
    main()
