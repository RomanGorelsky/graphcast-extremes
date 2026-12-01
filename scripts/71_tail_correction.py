"""Phase 7, prospect 1 (Mac, no GPU): tail-targeted correction by quantile mapping.

Same inputs as 43_apply_pbc.py (the R0 forecast of each case study and start, the
2016-2019 training hindcasts and the ERA5 truth cache), different correction - see
extremes/tailcorr.py:
  QM          full quantile mapping (the whole distribution of the hindcasts is
              matched to ERA5's)
  TailQM      the same mapping applied only in the tails (beyond the 85th / 15th
              percentile, fully beyond the 95th / 5th); typical days stay as R0
  TailQM-reg  TailQM learned only from hindcasts that started in the same K-means
              weather regime (Phase 2) as the forecast, in the event's sector
              (falls back to all hindcasts if fewer than --min-regime are left,
              and for events outside the regime sectors)
2 m temperature: both tails (heat and cold records); 10 m wind: speed corrected in the
upper tail, u and v rescaled to it (direction unchanged).

Writes results/phase4/forecasts_{QM,TailQM,TailQM-reg}/<event>_minus<d>d.nc (Phase 3
format) and results/phase4/harm_check_tail.csv (box-wide RMSE, all cells and times).
Then, as for PBC:
    for m in QM TailQM TailQM-reg; do python scripts/33_verify.py --label $m --forecasts results/phase4/forecasts_$m --no-maps; done
    python scripts/44_compare.py --labels R0 PBC QM TailQM TailQM-reg --tag _tail
    python scripts/45_robustness.py --labels R0 PBC QM TailQM TailQM-reg --tag _tail

    python scripts/71_tail_correction.py
    EXTREMES_SET=ext python scripts/71_tail_correction.py        # the extended event set

Phase 8 options (defaults reproduce Phase 7 exactly):
  --upper A B / --lower A B / --wind-upper A B
              tail bands: weight 0 at the A-th quantile level, 1 at the B-th
              (defaults 0.85 0.95 / 0.15 0.05; wind uses --upper unless given).
              Non-default bands get a label suffix automatically, e.g.
              TailQM_u90-99_l10-01, so Phase 7 results are never overwritten.
  --model R1  correct the fine-tuned run's forecasts (results/.../phase6/forecasts_R1)
              with a mapping learned from R1's OWN hindcasts
              (results/.../phase4/hindcasts_R1, 41_run_hindcasts.py --model R1).
              Labels get the prefix "R1+", e.g. R1+TailQM.
  --methods   which outputs to write (default all three; a band sweep needs only TailQM)
  --tag       extra label suffix

    EXTREMES_SET=ext python scripts/71_tail_correction.py --methods TailQM --upper 0.90 0.99 --lower 0.10 0.01
    EXTREMES_SET=ext python scripts/71_tail_correction.py --model R1 --methods TailQM
"""
import argparse

import numpy as np
import pandas as pd
import xarray

from extremes import paths, phase3, phase4, tailcorr

T2M, U, V = "2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind"
METHODS = ("QM", "TailQM", "TailQM-reg")


def quantity(ds, which: str, q: str) -> xarray.DataArray:
    if q == "t2m":
        return ds[f"{which}_{T2M}"]
    return np.hypot(ds[f"{which}_{U}"], ds[f"{which}_{V}"])


def rmse(a, b) -> float:
    return float(np.sqrt(np.nanmean((np.asarray(a) - np.asarray(b)) ** 2)))


def load_regimes():
    f = paths.RESULTS_DIR / "phase2" / "regimes_daily.csv"
    if not f.exists():
        print("(no results/phase2/regimes_daily.csv - TailQM-reg falls back to TailQM)")
        return None
    r = pd.read_csv(f, parse_dates=["date"]).set_index("date")
    r.index = r.index.normalize()
    return r


def regime_on(reg, sector: str, t) -> int | None:
    if reg is None or sector not in reg.columns:
        return None
    day = pd.Timestamp(t).normalize()
    return int(reg.at[day, sector]) if day in reg.index else None


def band_tag(upper, lower, wind_upper) -> str:
    """'' for the Phase 7 bands, else e.g. '_u90-99_l10-01' (+ '_w..' if wind differs)."""
    def pc(b):
        return "-".join(f"{round(100 * x):02d}" for x in b)
    if tuple(upper) == tailcorr.UPPER and tuple(lower) == tailcorr.LOWER and tuple(wind_upper) == tuple(upper):
        return ""
    t = f"_u{pc(upper)}_l{pc(lower)}"
    return t + (f"_w{pc(wind_upper)}" if tuple(wind_upper) != tuple(upper) else "")


def event_forecast_path(model: str, event_id: str, d: int):
    if model == "R0":
        return phase3.forecast_path(event_id, d)
    return paths.set_dir("phase6") / f"forecasts_{model}" / phase3.forecast_path(event_id, d).name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-hindcasts", type=int, default=20)
    ap.add_argument("--min-regime", type=int, default=15, help="fewest same-regime hindcasts for TailQM-reg")
    ap.add_argument("--radius", type=int, default=1, help="neighbouring cells pooled in the fit (1 = 3 x 3)")
    ap.add_argument("--model", default="R0", help="whose forecasts AND hindcasts: R0 (default) or e.g. R1")
    ap.add_argument("--upper", type=float, nargs=2, default=list(tailcorr.UPPER), metavar=("START", "FULL"))
    ap.add_argument("--lower", type=float, nargs=2, default=list(tailcorr.LOWER), metavar=("START", "FULL"))
    ap.add_argument("--wind-upper", type=float, nargs=2, default=None, metavar=("START", "FULL"))
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    ap.add_argument("--tag", default="", help="extra suffix for the output labels")
    a = ap.parse_args()
    upper, lower = tuple(a.upper), tuple(a.lower)
    wind_upper = tuple(a.wind_upper) if a.wind_upper else upper
    if not (upper[0] < upper[1] and lower[0] > lower[1] and wind_upper[0] < wind_upper[1]):
        ap.error("bands: --upper START < FULL, --lower START > FULL (e.g. --upper 0.85 0.95 --lower 0.15 0.05)")
    prefix = "" if a.model == "R0" else f"{a.model}+"
    suffix = band_tag(upper, lower, wind_upper) + a.tag
    label = {m: f"{prefix}{m}{suffix}" for m in a.methods}
    harm_file = phase4.OUT / f"harm_check_tail{'_' + a.model if prefix else ''}{suffix}.csv"
    print(f"model {a.model}; bands t2m upper {upper} lower {lower}, wind upper {wind_upper}; "
          f"outputs {', '.join(label.values())}", flush=True)

    cases = phase3.case_studies()
    reg = load_regimes() if "TailQM-reg" in a.methods else None
    for m in a.methods:
        (phase4.OUT / f"forecasts_{label[m]}").mkdir(parents=True, exist_ok=True)
    harm = []

    for c in cases.itertuples():
        tf = phase4.truth_path(c.event_id)
        if not tf.exists():
            print(f"{c.event_id}: no truth cache yet - skipped"); continue
        T = xarray.load_dataset(tf)
        for d in phase3.LEADS_DAYS:
            fp = event_forecast_path(a.model, c.event_id, d)
            if not fp.exists():
                print(f"{fp.name}: no {a.model} forecast - skipped"); continue
            F = xarray.load_dataset(fp)
            t_e = pd.Timestamp(F.attrs["init"])
            inits = [t for t in phase4.training_inits(t_e)
                     if phase4.hindcast_path(c.event_id, t, a.model).exists()]
            if len(inits) < a.min_hindcasts:
                print(f"{c.event_id} -{d} d: only {len(inits)} {a.model} hindcasts - skipped"); continue
            r_now = regime_on(reg, c.sector, t_e)
            same = [t for t in inits if r_now is not None and regime_on(reg, c.sector, t) == r_now]
            use_reg = len(same) >= a.min_regime
            H = {t: xarray.load_dataset(phase4.hindcast_path(c.event_id, t, a.model)) for t in inits}
            leads = pd.to_timedelta(F.time.values - np.datetime64(t_e))

            out = {m: F.copy(deep=True) for m in a.methods}
            for q in ("t2m", "wind"):
                Fq = quantity(F, "forecast", q).values                                        # (K, Y, X)
                truth_q = quantity(F, "truth", q).values

                def stack(ts):
                    Hq = np.stack([quantity(H[t], "forecast", q).values for t in ts])         # (J, K, Y, X)
                    Oq = np.stack([quantity(T.sel(time=t + leads), "truth", q).values for t in ts])
                    return Hq, Oq
                bands = dict(upper=True, lower=(q == "t2m"), upper_band=upper if q == "t2m" else wind_upper,
                             lower_band=lower)
                fit_all = tailcorr.mapping(Fq, *stack(inits), radius=a.radius)
                res = {"QM": np.where(fit_all["good"], fit_all["mapped"], Fq),
                       "TailQM": tailcorr.blend(Fq, fit_all, **bands)}
                if "TailQM-reg" in a.methods:
                    res["TailQM-reg"] = (tailcorr.blend(Fq, tailcorr.mapping(Fq, *stack(same), radius=a.radius),
                                                        **bands) if use_reg else res["TailQM"])
                row = dict(event_id=c.event_id, kind=c.kind, start_days=d, quantity=q, n_hindcasts=len(inits),
                           n_same_regime=len(same), regime_used=use_reg, rmse_base=rmse(Fq, truth_q))
                for m in a.methods:
                    X = res[m]
                    row[f"rmse_{label[m]}"] = rmse(X, truth_q)
                    if q == "t2m":
                        out[m][f"forecast_{T2M}"].values[:] = X
                    else:
                        speed = np.maximum(X, 0.0)
                        scale = np.where(Fq > 0.1, speed / np.maximum(Fq, 0.1), 1.0)
                        out[m][f"forecast_{U}"].values[:] = F[f"forecast_{U}"].values * scale
                        out[m][f"forecast_{V}"].values[:] = F[f"forecast_{V}"].values * scale
                harm.append(row)
            for m in a.methods:
                o = out[m]
                o.attrs.update(model=f"GraphCast_small ({a.model}) + {label[m]}", n_hindcasts=len(inits),
                               tail_upper=str(upper), tail_lower=str(lower), tail_wind_upper=str(wind_upper))
                o.to_netcdf(phase4.OUT / f"forecasts_{label[m]}" / fp.name)
            t2, wd = harm[-2], harm[-1]
            first = label[a.methods[0]]
            print(f"{c.event_id} -{d} d: {len(inits)} hindcasts ({len(same)} same regime"
                  f"{'' if use_reg else ', too few - all used'}); box RMSE t2m {a.model} {t2['rmse_base']:.2f} -> "
                  f"{first} {t2['rmse_' + first]:.2f} K, wind {wd['rmse_base']:.2f} -> {wd['rmse_' + first]:.2f} m/s",
                  flush=True)

    h = pd.DataFrame(harm).rename(columns={"rmse_base": f"rmse_{a.model}"})
    h.to_csv(harm_file, index=False)
    if len(h):
        print(f"\nbox-wide RMSE (all cells and times), mean over forecasts ({harm_file.name}):")
        print(h.groupby("quantity")[[f"rmse_{a.model}"] + [f"rmse_{label[m]}" for m in a.methods]]
              .mean().round(3).to_string())
    print("\nnext, on the Mac:")
    for m in a.methods:
        print(f"  python scripts/33_verify.py --label {label[m]} --forecasts {phase4.OUT / ('forecasts_' + label[m])} --no-maps")
    base = "R0" if a.model == "R0" else f"R0 {a.model}"
    print(f"  python scripts/75_full_window.py --labels {base} {' '.join(label.values())}")


if __name__ == "__main__":
    main()
