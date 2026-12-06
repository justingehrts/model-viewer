#!/usr/bin/env python3
"""Does weighting the Grand Ensemble by past skill beat equal shares per family?

Reads the forecast archive (forecast-archive branch: forecasts/KCMH/*.csv.gz and
observations/KCMH.csv, downloaded to a folder) and compares, by lead bucket, the CRPS of:

  pooled       every member equal (a 64-member family outvotes a 31-member one)
  equal share  each family equal (what the app does today)
  skill        family weights proportional to 1 / CRPS^2 of that family
  skill+bias   skill weights, and each family's mean error removed first
  bias only    equal share with each family's mean error removed
  best family  the single best family, for reference

Skill weights and biases are estimated leave-one-run-out (the run being scored is
left out of the estimate), so nothing scores itself. A second, causal check uses
only runs issued at least MIN_AGE_DAYS before the run being scored.

    python analyze.py ARCHIVE_DIR       # ARCHIVE_DIR has forecasts/*.csv.gz and obs.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

FAMILY = {"ecmwf_ifs025": "EPS", "ecmwf_aifs025": "AIFS", "gfs_seamless": "GEFS", "google_weathernext2_ensemble": "WeatherNext"}
BUCKETS = [(0, 48, "day1-2"), (48, 120, "day3-5"), (120, 1e9, "day6+")]
MIN_AGE_DAYS = 7


def wcrps(x, w, y):
    """CRPS of a weighted ensemble: sum w|x-y| - 1/2 sum w_i w_j |x_i-x_j|."""
    w = w / w.sum()
    return float(np.sum(w * np.abs(x - y)) - 0.5 * np.sum(w[:, None] * w[None, :] * np.abs(x[:, None] - x[None, :])))


def load(folder):
    folder = Path(folder)
    fc = pd.concat(pd.read_csv(f) for f in sorted((folder / "forecasts").glob("*.csv.gz")))
    fc = fc[fc.kind == "ensemble"].copy()
    fc["family"] = fc.model_slug.map(FAMILY)
    fc = fc.dropna(subset=["family"])
    obs = pd.read_csv(folder / "obs.csv").rename(columns={"temp_f": "obs_f"})
    fc = fc.merge(obs, on="valid_utc", how="inner")
    fc["bucket"] = pd.cut(fc.lead_hours, [b[0] for b in BUCKETS] + [1e9], right=False, labels=[b[2] for b in BUCKETS])
    fc["issued"] = pd.to_datetime(fc.issued_utc)
    return fc


def equal_share(fams):
    fams = np.asarray(fams)
    w = np.zeros(len(fams))
    names = list(dict.fromkeys(fams))
    for f in names:
        m = fams == f
        w[m] = 1 / m.sum() / len(names)
    return w


def main(folder):
    fc = load(folder)
    cases = []   # one row per (run, valid time)
    for (iss, val, b), g in fc.groupby(["issued_utc", "valid_utc", "bucket"], observed=True):
        cases.append(dict(issued=g.issued.iloc[0], run=iss, bucket=b, y=g.obs_f.iloc[0], x=g.temp_f.to_numpy(float), fam=g.family.to_numpy()))
    cases = pd.DataFrame(cases)
    families = sorted(FAMILY.values())

    # per-case, per-family CRPS and error (family mean - obs)
    rows = []
    for i, c in cases.iterrows():
        for f in families:
            m = c.fam == f
            if m.sum() == 0:
                continue
            xf = c.x[m]
            rows.append(dict(case=i, run=c.run, issued=c.issued, bucket=c.bucket, fam=f, crps=wcrps(xf, np.ones(len(xf)), c.y), err=xf.mean() - c.y))
    per = pd.DataFrame(rows)

    def estimates(mask, bucket):
        sub = per[mask & (per.bucket == bucket)]
        crps_f = sub.groupby("fam").crps.mean()
        bias_f = sub.groupby("fam").err.mean()
        return crps_f, bias_f

    out = []
    for i, c in cases.iterrows():
        res = dict(bucket=c.bucket)
        x, fam, y = c.x, c.fam, c.y
        res["pooled"] = wcrps(x, np.ones(len(x)), y)
        res["equal share"] = wcrps(x, equal_share(fam), y)
        for label, mask in (("loo", per.run != c.run), ("causal", per.issued <= c.issued - pd.Timedelta(days=MIN_AGE_DAYS))):
            if mask.sum() == 0 or not (mask & (per.bucket == c.bucket)).any():
                continue
            crps_f, bias_f = estimates(mask, c.bucket)
            wf = {f: 1 / crps_f[f] ** 2 for f in crps_f.index}
            w_member = np.array([wf.get(f, 0) / (fam == f).sum() for f in fam])
            res[f"skill ({label})"] = wcrps(x, w_member, y)
            xb = x - np.array([bias_f.get(f, 0) for f in fam])
            res[f"skill+bias ({label})"] = wcrps(xb, w_member, y)
            res[f"bias only ({label})"] = wcrps(xb, equal_share(fam), y)
        out.append(res)
    res = pd.DataFrame(out)
    print(f"{len(cases)} run x valid-time cases from {cases.run.nunique()} runs\n")
    print("Mean CRPS (°F, lower is better) by lead bucket and scheme")
    print(res.groupby("bucket").mean(numeric_only=True).round(3).T.to_string())
    print("\nCases scored per scheme (causal needs runs at least a week old):")
    print(res.groupby("bucket").count().T.to_string())
    print("\nEach family alone (CRPS by bucket) and its mean error (family mean - obs):")
    print(per.groupby(["fam", "bucket"], observed=True).agg(crps=("crps", "mean"), bias=("err", "mean")).round(2).unstack().to_string())


if __name__ == "__main__":
    main(sys.argv[1])
