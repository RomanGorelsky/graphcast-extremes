"""Phase 8 (a) (Mac, a few minutes, no GPU): false alarms over the WHOLE forecast.

33_verify.py counts forecast records only in each event's box during the event
(precision). Here the existing forecast files are scored again, every land cell-time
of the box in the full 10-day forecast, split into
  event     the event period [max(start of forecast, event start), event end] (= 33_verify)
  outside   all other forecast times: mostly ordinary weather around the event
  all       both together
with hits, misses, false alarms, hit rate, precision, frequency bias, CSI and the
false alarms per 1,000 land cell-times (extremes/contingency.py). No new forecasts are
needed. CSI of every label is compared with the base label (default R0) by resampling
whole events.

Forecast folders by label: R0 -> results/.../phase3/forecasts, R1..R5 ->
results/.../phase6/forecasts_<label>, anything else (PBC, TailQM, TailQM_u90-99_l10-01,
R1+TailQM, ...) -> results/.../phase4/forecasts_<label>; or give --dir LABEL=PATH.

    EXTREMES_SET=ext python scripts/75_full_window.py --labels R0 R1 PBC TailQM
    EXTREMES_SET=ext python scripts/75_full_window.py --labels R0 R1 TailQM R1+TailQM --kinds all

Writes results/.../phase8/full_window_counts<tag>.csv (one row per label, event, kind,
start, window), full_window_summary<tag>.csv and full_window_csi_vs_<base><tag>.csv,
and prints the tables.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray

from extremes import contingency, paths, phase1, phase3, phase4

OUT = paths.set_dir("phase8")
WINDOWS = ("event", "outside", "all")


def forecast_dir(label: str, overrides: dict) -> Path:
    if label in overrides:
        return Path(overrides[label])
    if label == "R0":
        return phase3.FORECASTS
    if re.fullmatch(r"R\d", label):
        return paths.set_dir("phase6") / f"forecasts_{label}"
    return phase4.OUT / f"forecasts_{label}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", default=["R0", "R1", "PBC", "TailQM"])
    ap.add_argument("--base", default="R0")
    ap.add_argument("--dir", nargs="*", default=[], metavar="LABEL=PATH", help="forecast folder of a label")
    ap.add_argument("--kinds", choices=("own", "all"), default="own",
                    help="own: only the event's kind in its box (as 33_verify); all: heat, cold and wind in every box")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.base not in a.labels:
        a.labels = [a.base] + a.labels
    overrides = dict(x.split("=", 1) for x in a.dir)
    dirs = {lab: forecast_dir(lab, overrides) for lab in a.labels}
    for lab, d in dirs.items():
        print(f"{lab:24s} {d}{'' if d.exists() else '   <- MISSING'}")
    missing = [lab for lab, d in dirs.items() if not d.exists()]
    if missing:
        raise SystemExit(f"no forecast folder for {missing}")

    th = xarray.load_dataset(phase1.thresholds_path())
    mask_all = th["analysis_mask"].astype(bool)
    cases = phase3.case_studies()
    rows = []
    for c in cases.itertuples():
        kinds = (c.kind,) if a.kinds == "own" else contingency.KINDS
        for d in phase3.LEADS_DAYS:
            name = phase3.forecast_path(c.event_id, d).name
            if not all((dirs[lab] / name).exists() for lab in a.labels):
                print(f"{name}: not available for every label - skipped")
                continue
            for lab in a.labels:
                fc = xarray.load_dataset(dirs[lab] / name)
                init = pd.Timestamp(fc.attrs["init"])
                times = pd.DatetimeIndex(fc.time.values)
                in_event = (times >= max(init, pd.Timestamp(c.start))) & (times <= pd.Timestamp(c.end))
                sel = {"event": in_event, "outside": ~in_event, "all": np.ones(len(times), bool)}
                m = mask_all.sel(lat=fc.lat, lon=fc.lon).transpose("lat", "lon").values[None]
                for kind in kinds:
                    f = contingency.field(fc, "forecast", kind).transpose("time", "lat", "lon")
                    o = contingency.field(fc, "truth", kind).transpose("time", "lat", "lon")
                    thr = contingency.thresholds_on(th, kind, f).transpose("time", "lat", "lon").values
                    fv, ov = f.values, o.values
                    for w, keep in sel.items():
                        if not keep.any():
                            continue
                        rows.append(dict(label=lab, event_id=c.event_id, event_kind=c.kind, kind=kind,
                                         start_days=d, window=w,
                                         **contingency.counts(fv[keep], ov[keep], thr[keep], m, kind)))
        print(f"{c.event_id}: done", flush=True)

    t = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / f"full_window_counts{a.tag}.csv", index=False)
    s = contingency.summarise(t, ["label", "kind", "start_days", "window"])
    s.to_csv(OUT / f"full_window_summary{a.tag}.csv", index=False)

    pd.set_option("display.width", 200)
    for w in WINDOWS:
        print(f"\n=== window: {w}  (pod = hit rate, fa_per_1000 = false alarms per 1,000 land cell-times)")
        for kind in contingency.KINDS:
            x = s[(s.window == w) & (s.kind == kind)]
            if x.empty:
                continue
            print(f"-- {kind}")
            piv = x.pivot(index="label", columns="start_days", values=["pod", "precision", "freq_bias", "csi",
                                                                      "fa_per_1000"]).reindex(a.labels)
            print(piv.round(3).to_string())

    print(f"\n=== CSI difference against {a.base}, window 'all', 95% range from resampling events")
    br = []
    for (kind, d), g in t[t.window == "all"].groupby(["kind", "start_days"]):
        for lab in a.labels:
            if lab == a.base:
                continue
            r = contingency.bootstrap_diff(g, lab, a.base, "csi", B=a.bootstrap)
            br.append(dict(kind=kind, start_days=d, label=lab, **r))
            print(f"  {kind:4s} -{d} d {lab:24s} {r['diff']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]"
                  f"{'  consistent' if r['consistent'] else ''}")
    pd.DataFrame(br).to_csv(OUT / f"full_window_csi_vs_{a.base}{a.tag}.csv", index=False)
    print("written:", OUT)


if __name__ == "__main__":
    main()
