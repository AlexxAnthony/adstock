"""Fit the MMM to Inflow's fund-marketing data and score it against the truth.

Inflow (https://github.com/AlexxAnthony/inflow) is a lakehouse that turns raw ad,
email, web and dealing data into a weekly modelling table (gold.mmm_weekly). Its
data simulator records how much each channel really drove, which allows something
real-world MMM never can: checking the model's answer against the right answer.

Steps
  1. Holdout fit: train on the first 91 weeks, forecast the last 13 (one quarter)
  2. Full fit on all 104 weeks
  3. Channel ROI (GBP of subscriptions per GBP spent) with 90% intervals, compared
     with the true ROI and with last-touch attribution

Run:  python scripts/fit_inflow.py      (about 2-4 minutes)
Out:  artifacts/inflow/
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from adstock.data import (INFLOW_CHANNEL_NAMES, INFLOW_CHANNELS, INFLOW_CONTROLS,  # noqa: E402
                          INFLOW_TRUTH, load_inflow, prepare)
from adstock.model import extract_draws, fit  # noqa: E402
from adstock.posterior import Posterior  # noqa: E402
from fit_model import diagnostics, mape, r2  # noqa: E402

ART = ROOT / "artifacts" / "inflow"
ART.mkdir(parents=True, exist_ok=True)
HOLDOUT_WEEKS = 13
CH, CTRL = INFLOW_CHANNELS, INFLOW_CONTROLS
TRUTH_KEY = {c: c.removeprefix("spend_") for c in CH}


def predict(post: Posterior, df: pd.DataFrame, rng):
    base = post.baseline(df["date"], np.arange(len(df)), df[CTRL].to_numpy(), df["event"].to_numpy())
    contrib = post.media_contrib(df[CH].to_numpy())
    mu = base + contrib.sum(axis=2)
    noise = rng.normal(0, 1, mu.shape) * post.draws["sigma"][:, None] * post.y_scale
    return mu, mu + noise, contrib


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--outcome", choices=["gbp", "count"], default="gbp",
                    help="gbp: model gross subscriptions in GBP. count: model the number of "
                         "subscription deals (less noisy) and convert back to GBP with the average deal size")
    ap.add_argument("--lift-test", nargs="*", default=None, choices=[c.removeprefix("spend_") for c in CH],
                    help="calibrate with simulated lift tests on these channels (measured ROI with 25%% error), "
                         "e.g. --lift-test linkedin google_search")
    args = ap.parse_args()
    global ART
    tag = ("_lift_" + "_".join(args.lift_test)) if args.lift_test else ""
    ART = ART / (args.outcome + tag)
    ART.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(7)
    df = load_inflow()
    avg_ticket = df["gross_subscriptions_gbp"].sum() / df["n_subscriptions"].sum()
    to_gbp = 1.0
    if args.outcome == "count":
        df["revenue"] = df["n_subscriptions"].astype(float)
        to_gbp = avg_ticket
    T = len(df)
    y = df["revenue"].to_numpy()

    lift_tests, lift_record = None, None
    if args.lift_test:
        # A geo holdout test measures a channel's ROI with error. Simulate each
        # measurement once (fixed seed per channel) from the true ROI; the model only
        # ever sees the measured result and its standard error.
        truth_all = json.loads(INFLOW_TRUTH.read_text())["channel_summary"]
        lift_tests, lift_record = [], []
        for name in args.lift_test:
            seed = 2026 + CH.index(f"spend_{name}")
            measured = truth_all[name]["true_inflow_roi"] * (1 + np.random.default_rng(seed).normal(0, 0.25))
            se = 0.25 * measured
            lift_tests.append({"channel": CH.index(f"spend_{name}"), "roi": measured / to_gbp, "se": se / to_gbp})
            lift_record.append({"channel": INFLOW_CHANNEL_NAMES[f"spend_{name}"], "measured_roi": measured,
                                "standard_error": se,
                                "note": "simulated experiment: true ROI x (1 + N(0, 0.25))"})
        print("lift tests:", lift_record)

    # ---------------- 1. holdout ----------------
    train, test = slice(0, T - HOLDOUT_WEEKS), np.arange(T - HOLDOUT_WEEKS, T)
    t0 = time.time()
    p_h = prepare(df, fit_rows=train, channels=CH, controls=CTRL)
    _, idata_h = fit(p_h, obs_idx=np.arange(T - HOLDOUT_WEEKS), lift_tests=lift_tests)
    diag_h = diagnostics(idata_h)
    print(f"holdout fit {time.time() - t0:.0f}s {diag_h}")
    post_h = Posterior(extract_draws(idata_h), p_h.media_scale, p_h.ctrl_scale, p_h.y_scale, T)
    mu_h, pred_h, _ = predict(post_h, df, rng)
    # consistency check on ALL draws, so sampling a subset can't cause a false alarm
    post_all = Posterior(extract_draws(idata_h, n=10**9), p_h.media_scale, p_h.ctrl_scale, p_h.y_scale, T)
    mu_all = predict(post_all, df, rng)[0].mean(0)
    mu_pm = idata_h.posterior["mu"].mean(("chain", "draw")).values * p_h.y_scale
    gap = float(np.max(np.abs(mu_all - mu_pm) / np.abs(mu_pm)))
    print(f"numpy vs PyMC max relative gap: {gap:.4%}")
    assert gap < 0.01, f"numpy forward model disagrees with PyMC ({gap:.2%})"

    lo, hi = np.percentile(pred_h[:, test], [5, 95], axis=0)
    Xb = np.column_stack([np.ones(T), p_h.trend, p_h.fourier, p_h.X_ctrl, p_h.event])
    coef, *_ = np.linalg.lstsq(Xb[train], y[train], rcond=None)
    no_media = Xb[test] @ coef
    naive = y[test - 52]
    holdout = {
        "weeks": HOLDOUT_WEEKS,
        "mmm": {"mape": mape(y[test], mu_h.mean(0)[test]), "r2": r2(y[test], mu_h.mean(0)[test]),
                "coverage_90": float(np.mean((y[test] >= lo) & (y[test] <= hi)) * 100)},
        "no_media_regression": {"mape": mape(y[test], no_media), "r2": r2(y[test], no_media)},
        "same_week_last_year": {"mape": mape(y[test], naive), "r2": r2(y[test], naive)},
        "diagnostics": diag_h,
    }
    pd.DataFrame({"date": df["date"].iloc[test], "actual": y[test], "mmm": mu_h.mean(0)[test],
                  "mmm_lo": lo, "mmm_hi": hi, "no_media": no_media, "same_week_last_year": naive}
                 ).to_csv(ART / "holdout.csv", index=False)
    print(json.dumps(holdout, indent=2))

    # ---------------- 2. full fit ----------------
    t0 = time.time()
    p = prepare(df, channels=CH, controls=CTRL)
    _, idata = fit(p, lift_tests=lift_tests)
    diag = diagnostics(idata)
    print(f"full fit {time.time() - t0:.0f}s {diag}")
    draws = extract_draws(idata)
    np.savez_compressed(ART / "posterior_draws.npz", **draws)
    post = Posterior(draws, p.media_scale, p.ctrl_scale, p.y_scale, T)
    mu, pred, contrib = predict(post, df, rng)

    fitted = pd.DataFrame({"date": df["date"], "actual": y, "fitted": mu.mean(0),
                           "fitted_lo": np.percentile(pred, 5, 0), "fitted_hi": np.percentile(pred, 95, 0),
                           "baseline": (mu - contrib.sum(2)).mean(0)})
    for i, c in enumerate(CH):
        fitted[c] = contrib[:, :, i].mean(0)
    fitted.to_csv(ART / "fitted.csv", index=False)

    # ---------------- 3. score against the truth ----------------
    truth = json.loads(INFLOW_TRUTH.read_text())["channel_summary"]
    lt = pd.read_csv(ROOT / "data" / "raw" / "inflow_attribution.csv")
    lt = lt[lt.model == "last_touch"].set_index("channel")["attributed_gbp"]
    spend = df[CH].sum().to_numpy()
    roi_draws = contrib.sum(axis=1) * to_gbp / spend              # (D, C) GBP per GBP
    media_share = float(contrib.sum(axis=(1, 2)).mean() / y.sum())
    rows = []
    for i, c in enumerate(CH):
        k = TRUTH_KEY[c]
        true_roi = truth[k]["true_inflow_roi"]
        r = roi_draws[:, i]
        lo_, hi_ = np.percentile(r, [5, 95])
        rows.append({
            "channel": INFLOW_CHANNEL_NAMES[c], "spend_gbp": spend[i],
            "true_roi": true_roi,
            "mmm_roi_mean": r.mean(), "mmm_roi_lo": lo_, "mmm_roi_hi": hi_,
            "truth_in_90pct_interval": bool(lo_ <= true_roi <= hi_),
            "mmm_error_pct": (r.mean() / true_roi - 1) * 100,
            "last_touch_roi": float(lt.get(k, 0.0)) / spend[i],
            "last_touch_error_pct": (float(lt.get(k, 0.0)) / spend[i] / true_roi - 1) * 100,
        })
    roi = pd.DataFrame(rows)
    roi.to_csv(ART / "roi_vs_truth.csv", index=False)

    # Does the model rank channels the same way as the truth?
    rank = lambda s: s.rank(ascending=False).astype(int).tolist()  # noqa: E731
    tw = pd.read_csv(ROOT / "data" / "raw" / "inflow_weekly_truth.csv")
    true_share = float(sum(tw[f"lift_gbp_{TRUTH_KEY[c]}"].sum() for c in CH) / df["gross_subscriptions_gbp"].sum())
    summary = {
        "outcome": args.outcome,
        "lift_test": lift_record,
        "paid_media_share_of_subscriptions": {"mmm": media_share, "truth": true_share},
        "truth_inside_90pct_interval": f"{int(roi.truth_in_90pct_interval.sum())} of {len(roi)} channels",
        "mean_abs_error_pct": {"mmm": float(roi.mmm_error_pct.abs().mean()),
                               "last_touch": float(roi.last_touch_error_pct.abs().mean())},
        "ranking": {"truth": rank(roi.true_roi), "mmm": rank(roi.mmm_roi_mean),
                    "last_touch": rank(roi.last_touch_roi)},
        "spearman_vs_truth": {"mmm": float(roi.true_roi.corr(roi.mmm_roi_mean, method="spearman")),
                              "last_touch": float(roi.true_roi.corr(roi.last_touch_roi, method="spearman"))},
    }
    meta = {"dataset": "inflow", "channels": CH, "controls": CTRL,
            "media_scale": p.media_scale.tolist(), "ctrl_scale": p.ctrl_scale.tolist(),
            "y_scale": p.y_scale, "n_weeks": T,
            "date_start": str(df["date"].min().date()), "date_end": str(df["date"].max().date()),
            "in_sample": {"mape": mape(y, mu.mean(0)), "r2": r2(y, mu.mean(0))},
            "holdout": holdout, "diagnostics": diag, "recovery": summary}
    (ART / "meta.json").write_text(json.dumps(meta, indent=2))

    pd.set_option("display.width", 200)
    print(roi.round(1).to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
