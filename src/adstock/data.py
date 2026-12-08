"""Load and prepare weekly data for modelling.

Two datasets are supported:
  * Robyn's simulated weekly dataset (the default, used by the dashboard)
  * Inflow's gold.mmm_weekly table - a UK fund manager's weekly marketing spend
    and fund subscriptions, produced by the Inflow lakehouse
    (https://github.com/AlexxAnthony/inflow), which also records the true
    channel effects so the model can be scored against them.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "dt_simulated_weekly.csv"

CHANNELS = ["tv_S", "ooh_S", "print_S", "facebook_S", "search_S"]
CHANNEL_NAMES = {
    "tv_S": "TV",
    "ooh_S": "Out-of-home",
    "print_S": "Print",
    "facebook_S": "Facebook",
    "search_S": "Paid search",
}
CONTROLS = ["competitor_sales_B", "newsletter"]
N_FOURIER = 2  # yearly seasonality harmonics


@dataclass
class Prepared:
    df: pd.DataFrame          # tidy weekly data
    X_media: np.ndarray       # (T, C) spend scaled by channel max
    X_ctrl: np.ndarray        # (T, K) controls scaled by max
    fourier: np.ndarray       # (T, 2*N_FOURIER)
    event: np.ndarray         # (T,) 1 in event weeks
    trend: np.ndarray         # (T,) 0..1
    y: np.ndarray             # (T,) revenue / y_scale
    media_scale: np.ndarray   # (C,)
    ctrl_scale: np.ndarray    # (K,)
    y_scale: float


def load_raw(path: Path = RAW) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["DATE"]).rename(columns={"DATE": "date"})
    df["event"] = (df["events"] != "na").astype(int)
    return df.sort_values("date").reset_index(drop=True)


def fourier_features(dates: pd.Series, n: int = N_FOURIER) -> np.ndarray:
    day = dates.dt.dayofyear.to_numpy() / 365.25
    cols = []
    for k in range(1, n + 1):
        cols += [np.sin(2 * np.pi * k * day), np.cos(2 * np.pi * k * day)]
    return np.column_stack(cols)


# --------------------------------------------------------------------------
# Inflow (fund marketing) dataset
# --------------------------------------------------------------------------
INFLOW_RAW = ROOT / "data" / "raw" / "inflow_mmm_weekly.csv"
INFLOW_TRUTH = ROOT / "data" / "raw" / "inflow_ground_truth.json"
INFLOW_CHANNELS = ["spend_linkedin", "spend_google_search", "spend_display",
                   "spend_trade_press", "spend_webinars"]
INFLOW_CHANNEL_NAMES = {
    "spend_linkedin": "LinkedIn",
    "spend_google_search": "Google Search",
    "spend_display": "Display",
    "spend_trade_press": "Trade press",
    "spend_webinars": "Webinars",
}
# ISA season and the market drive adviser demand; Christmas and August suppress it;
# email clicks capture the owned (unpaid) channel.
INFLOW_CONTROLS = ["isa_season", "christmas", "august", "market_return_4w", "email_clicks"]


def load_inflow(path: Path = INFLOW_RAW) -> pd.DataFrame:
    """Inflow's weekly modelling table, renamed to the columns the model expects:
    `revenue` = gross fund subscriptions (GBP), `event` = the last-minute ISA rush weeks."""
    df = pd.read_csv(path, parse_dates=["week_start"]).rename(columns={"week_start": "date"})
    df = df.sort_values("date").reset_index(drop=True)
    df["revenue"] = df["gross_subscriptions_gbp"]
    df["event"] = df["isa_deadline_weeks"].astype(int)
    # Adviser demand follows the market over roughly the past month
    df["market_return_4w"] = (df["index_close"] / df["index_close"].shift(4) - 1).fillna(0.0)
    return df


def prepare(df: pd.DataFrame, fit_rows: slice | None = None,
            channels: list[str] = CHANNELS, controls: list[str] = CONTROLS) -> Prepared:
    """Scale features. Scales are taken from `fit_rows` only so a holdout test
    never sees information from the weeks it is scored on."""
    fit = df.iloc[fit_rows] if fit_rows is not None else df
    media_scale = fit[channels].max().to_numpy()
    ctrl_scale = fit[controls].abs().max().to_numpy()
    y_scale = float(fit["revenue"].max())
    t = np.arange(len(df)) / (len(df) - 1)
    return Prepared(
        df=df,
        X_media=df[channels].to_numpy() / media_scale,
        X_ctrl=df[controls].to_numpy() / ctrl_scale,
        fourier=fourier_features(df["date"]),
        event=df["event"].to_numpy().astype(float),
        trend=t,
        y=df["revenue"].to_numpy() / y_scale,
        media_scale=media_scale,
        ctrl_scale=ctrl_scale,
        y_scale=y_scale,
    )
