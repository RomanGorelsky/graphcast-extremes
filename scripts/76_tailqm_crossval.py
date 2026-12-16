"""Phase 8 (b) (Mac, no GPU, ~1 h for the 14-event set): TailQM tested on the
hindcasts themselves, one year left out at a time, and the tail band chosen there.

Why: the test events were chosen because a record happened, so they say little about
false alarms on ordinary days, and choosing TailQM's band on them would tune the method
on its own test set. The 2016-2019 hindcasts (the R0 forecasts TailQM learns from)
contain mostly ordinary weather and some records (cells beyond their 1979-2015
monthly extreme), and nothing of 2020-2022.

For every event box and every hindcast h (start t, year Y) in it:
  training  = the box's hindcasts of the OTHER years within +-7 days of t's calendar
              date (as in the real correction, which never sees the year it corrects)
  corrected = TailQM(h) for every band in --bands (one fit, many bands), plus QM and raw
  scored    = every land cell-time of the 10 days against ERA5 and the 1979-2015
              thresholds: hits, misses, false alarms, hit rate, precision, frequency bias,
              CSI, mean intensity error on observed records, RMSE (contingency.py)
by lead day. Heat, cold and wind are scored in every box (a record of any kind counts).

Writes results/.../phase8/crossval_counts<tag>.csv, crossval_summary<tag>.csv,
crossval_csi_vs_raw<tag>.csv and prints, per kind, the band with the highest CSI over
lead days 1-7, or, when bands are tied within --tol, the gentlest of them (fewest
false alarms, lowest RMSE) - the choice to carry to the test events with
71_tail_correction.py.

    python scripts/76_tailqm_crossval.py                         # 14-event boxes, 2016-2019 (4 folds)
    python scripts/76_tailqm_crossval.py --max-events 2          # quick check first
    EXTREMES_SET=ext python scripts/76_tailqm_crossval.py        # 102 boxes, 2018-2019 (2 folds, thin fits)
    EXTREMES_SET=ext python scripts/76_tailqm_crossval.py --model R1   # needs R1 hindcasts (Phase 8 (d))
"""
import argparse

import numpy as np
import pandas as pd
import xarray

from extremes import contingency, paths, phase1, phase3, phase4, tailcorr

OUT = paths.set_dir("phase8")
DEFAULT_BANDS = ["95-99", "90-99", "90-98", "85-95", "80-95", "75-90", "70-90"]
REPORT_DAYS = (1, 3, 5, 7)


def parse_band(s: str):
    a, b = (int(x) / 100 for x in s.split("-"))
    return (a, b), (round(1 - a, 3), round(1 - b, 3))          # upper band, mirrored lower band


def calendar_gap(a: pd.Timestamp, b: pd.Timestamp) -> int:
    d = abs(a.day_of_year - b.day_of_year)
    return min(d, 365 - d)


def speed(ds, which):
    return np.hypot(ds[f"{which}_{contingency.U}"], ds[f"{which}_{contingency.V}"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="R0", help="whose hindcasts (R0, or R1 after 41_run_hindcasts.py --model R1)")
    ap.add_argument("--bands", nargs="+", default=DEFAULT_BANDS,
                    help="upper bands as START-FULL percentiles; the lower band is the mirror (85-95 -> 15-05)")
    ap.add_argument("--half-window", type=int, default=phase4.HALF_WINDOW)
    ap.add_argument("--min-train", type=int, default=10, help="fewest training hindcasts to correct one")
    ap.add_argument("--radius", type=int, default=1)
    ap.add_argument("--max-events", type=int, default=None)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--tol", type=float, default=0.005,
                    help="bands within this CSI of the best count as tied; the gentlest tied band is chosen")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    bands = {f"TailQM_{s}": parse_band(s) for s in a.bands}
    th = xarray.load_dataset(phase1.thresholds_path())
    mask_all = th["analysis_mask"].astype(bool)
    cases = phase3.case_studies()
    if a.max_events:
        cases = cases.head(a.max_events)
    hdir = phase4.hindcast_dir(a.model)
    print(f"{len(cases)} event boxes, hindcasts of {a.model} in {hdir}; bands: {', '.join(a.bands)}", flush=True)

    rows = []
    for n_ev, c in enumerate(cases.itertuples(), 1):
        files = sorted(f for f in (hdir / c.event_id).glob("*.nc") if not f.name.endswith(".part.nc"))
        tf = phase4.truth_path(c.event_id)
        if len(files) < a.min_train + 1 or not tf.exists():
            print(f"{c.event_id}: {len(files)} hindcasts, truth {'ok' if tf.exists() else 'missing'} - skipped")
            continue
        T = xarray.load_dataset(tf)
        H = {}
        for f in files:
            ds = xarray.load_dataset(f)
            H[pd.Timestamp(ds.attrs["init"])] = ds
        inits = sorted(H)
        any_ds = H[inits[0]]
        leads = pd.to_timedelta(any_ds.time.values - np.datetime64(inits[0]))
        K = len(leads)
        mask = mask_all.sel(lat=any_ds.lat, lon=any_ds.lon).transpose("lat", "lon").values[None]
        # arrays once per event: forecast and truth of every hindcast, (J, K, Y, X)
        fc = {"t2m": np.stack([H[t][f"forecast_{contingency.T2M}"].transpose("time", "lat", "lon").values
                               for t in inits]),
              "wind": np.stack([speed(H[t], "forecast").transpose("time", "lat", "lon").values for t in inits])}
        truth = {"t2m": np.stack([T[f"truth_{contingency.T2M}"].sel(time=t + leads).transpose("time", "lat", "lon")
                                  .values for t in inits]),
                 "wind": np.stack([speed(T.sel(time=t + leads), "truth").transpose("time", "lat", "lon").values
                                   for t in inits])}
        thr = {kind: np.stack([th[contingency.TH_VAR[kind]].sel(month=pd.DatetimeIndex(t + leads).month)
                               .sel(lat=any_ds.lat, lon=any_ds.lon).transpose("month", "lat", "lon").values
                               for t in inits]) for kind in contingency.KINDS}
        n_done = 0
        for j, t in enumerate(inits):
            train = [i for i, u in enumerate(inits) if u.year != t.year and calendar_gap(u, t) <= a.half_window]
            if len(train) < a.min_train:
                continue
            versions = {}
            for q in ("t2m", "wind"):
                F = fc[q][j]
                m = tailcorr.mapping(F, fc[q][train], truth[q][train], radius=a.radius)
                v = {"raw": F, "QM": np.where(m["good"], m["mapped"], F)}
                for name, (ub, lb) in bands.items():
                    v[name] = tailcorr.blend(F, m, upper=True, lower=(q == "t2m"), upper_band=ub, lower_band=lb)
                versions[q] = v
            for kind in contingency.KINDS:
                q = "wind" if kind == "wind" else "t2m"
                obs = truth[q][j]
                for name, F in versions[q].items():
                    for day in range(1, K // 4 + 1):
                        sl = slice(4 * (day - 1), 4 * day)
                        rows.append(dict(event_id=c.event_id, init=t, year=t.year, cluster=f"{c.event_id}|{t.year}",
                                         label=name, kind=kind, lead_day=day, n_train=len(train),
                                         **contingency.counts(F[sl], obs[sl], thr[kind][j][sl], mask, kind)))
            n_done += 1
        print(f"[{n_ev}/{len(cases)}] {c.event_id}: {n_done} of {len(inits)} hindcasts corrected and scored",
              flush=True)

    t = pd.DataFrame(rows)
    if t.empty:
        raise SystemExit("nothing scored - check the hindcast and truth folders")
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / f"crossval_counts{a.tag}.csv", index=False)
    s = contingency.summarise(t, ["label", "kind", "lead_day"])
    s7 = contingency.summarise(t[t.lead_day <= 7].assign(lead_day="1-7"), ["label", "kind", "lead_day"])
    summ = pd.concat([s, s7], ignore_index=True)
    summ.to_csv(OUT / f"crossval_summary{a.tag}.csv", index=False)

    labels = ["raw", "QM"] + list(bands)
    pd.set_option("display.width", 200)
    for kind in contingency.KINDS:
        x = summ[(summ.kind == kind) & summ.lead_day.isin(list(REPORT_DAYS) + ["1-7"])]
        obs = int(x[(x.label == "raw") & (x.lead_day == "1-7")].eval("hits + misses").iloc[0])
        print(f"\n=== {kind}: {obs:,} observed record cell-times in days 1-7 of the hindcasts")
        piv = x.pivot(index="label", columns="lead_day", values=["pod", "precision", "freq_bias", "csi", "rmse"])
        print(piv.reindex(labels).round(3).to_string())

    print("\n=== CSI difference against raw, lead days 1-7 pooled, 95% range from resampling event-years")
    br, choice = [], {}
    tt = t[t.lead_day <= 7]
    for kind, g in tt.groupby("kind"):
        g = g.groupby(["label", "cluster"])[["n", "hits", "misses", "false_alarms", "sum_ie", "sq_err"]].sum() \
             .reset_index()
        for lab in labels[1:]:
            r = contingency.bootstrap_diff(g, lab, "raw", "csi", cluster="cluster", B=a.bootstrap)
            br.append(dict(kind=kind, label=lab, **r))
            print(f"  {kind:4s} {lab:16s} {r['diff']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
                  f"{'  consistent' if r['consistent'] else ''}")
        x = s7[(s7.kind == kind) & s7.label.isin(list(bands))].set_index("label").loc[list(bands)]
        tied = x[x.csi >= x.csi.max() - a.tol]                  # --bands are listed gentlest first
        choice[kind] = tied.iloc[0].rename(tied.index[0])
    pd.DataFrame(br).to_csv(OUT / f"crossval_csi_vs_raw{a.tag}.csv", index=False)

    print(f"\n=== chosen band per kind (gentlest band within {a.tol} of the highest CSI over lead days 1-7, "
          f"decided on 2016-2019 only):")
    for kind, r in choice.items():
        print(f"  {kind:4s} {r.name}: CSI {r.csi:.3f}, hit rate {r.pod:.3f}, precision {r.precision:.3f}, "
              f"frequency bias {r.freq_bias:.2f}")
    ub_t = bands[choice["heat"].name][0]
    lb_t = bands[choice["cold"].name][1]
    ub_w = bands[choice["wind"].name][0]
    print("\nto apply them once to the test events:")
    print(f"  EXTREMES_SET=ext python scripts/71_tail_correction.py --methods TailQM --model {a.model} "
          f"--upper {ub_t[0]} {ub_t[1]} --lower {lb_t[0]} {lb_t[1]} --wind-upper {ub_w[0]} {ub_w[1]} --tag _cv")
    print("written:", OUT)


if __name__ == "__main__":
    main()
