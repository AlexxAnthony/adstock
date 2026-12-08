"""Tests for the Inflow dataset loader and lift-test calibration."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adstock.data import INFLOW_CHANNELS, INFLOW_CONTROLS, load_inflow, prepare  # noqa: E402


def test_inflow_loads_with_model_columns():
    df = load_inflow()
    assert len(df) == 104
    assert df["date"].dt.weekday.eq(0).all()  # Monday-starting weeks
    assert (df["revenue"] == df["gross_subscriptions_gbp"]).all()
    assert set(df["event"].unique()) <= {0, 1}
    p = prepare(df, channels=INFLOW_CHANNELS, controls=INFLOW_CONTROLS)
    assert p.X_media.shape == (104, len(INFLOW_CHANNELS))
    assert np.nanmax(np.abs(p.X_ctrl)) <= 1.0 + 1e-9  # negative market returns scaled correctly


def test_lift_test_adds_calibration_likelihood():
    from adstock.model import build_model

    p = prepare(load_inflow(), channels=INFLOW_CHANNELS, controls=INFLOW_CONTROLS)
    plain = build_model(p)
    calibrated = build_model(p, lift_tests=[{"channel": 0, "roi": 50.0, "se": 10.0}])
    assert "lift_test_0" not in plain.named_vars
    assert "lift_test_0" in calibrated.named_vars
    assert calibrated["lift_test_0"] in calibrated.observed_RVs
