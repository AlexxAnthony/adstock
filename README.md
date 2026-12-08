# Adstock - Marketing Mix Model & Budget Optimiser

A Bayesian **marketing mix model (MMM)** built from scratch in PyMC, with a Streamlit dashboard
for channel ROI, response curves, next-quarter forecasting and budget optimisation.

**Live dashboard:** https://adstock-mmm.streamlit.app| **Code:** https://github.com/AlexxAnthony/adstock

## The question

> "If I have a fixed budget next quarter, how should I split it across TV, out-of-home, print,
> Facebook and paid search, and what revenue will that produce?"

MMM answers this from aggregate weekly spend and sales, with no cookies or user-level tracking.
That's why it has come back into use as third-party tracking has declined.

## Key findings

Data: Meta Robyn's simulated weekly dataset, 208 weeks, Nov 2015 - Nov 2019.

| Finding | Evidence |
|---|---|
| Out-of-home takes 62% of the budget but returns about **£0.69 per £1** | 90% interval £0.10-£1.47; only a 22% probability it breaks even |
| TV is the most dependable channel at **£5.75 per £1** | Tightest interval (£4.13-£7.55) |
| Facebook and search have high average ROI but **wide uncertainty** | Their spend varies little, so the data can't pin them down. Test before scaling |
| Re-allocating the **same budget** within ±50% guard-rails adds about **£587k revenue per quarter** | 97% posterior probability of beating the current mix |

## How the model works

```
revenue_t = baseline_t + Σ_channels β_c · saturation_c( adstock_c( spend_c ) )_t + noise
baseline_t = intercept + trend + yearly seasonality (Fourier) + competitor sales + newsletter + events
```

- **Adstock (carryover):** geometric decay over 8 weeks, with the decay rate learned per channel
- **Saturation (diminishing returns):** logistic curve, with the shape learned per channel
- **Bayesian inference:** NUTS sampler, 4 chains × 1,000 draws. Every output in the dashboard is computed
  across 1,000 posterior draws, so each number comes with a credible interval
- **Budget optimiser:** SciPy SLSQP maximises expected media revenue across all draws, subject to
  the budget total and per-channel guard-rails

The dashboard doesn't run PyMC. It reruns the model in numpy from the saved posterior draws. The fit
script asserts that the numpy version matches PyMC to within 1%, so the app starts instantly and sliders
update live.

## Validation

| Check | Result |
|---|---|
| 26-week out-of-sample forecast | MAPE **4.4%** vs 22.3% for "same week last year" |
| Interval calibration | 100% of holdout weeks inside the 90% interval (slightly conservative) |
| Convergence | max R-hat 1.005, min ESS 1,237, 1 divergence in 4,000 draws |
| **Parameter recovery** (simulate from known parameters, refit, check) | True ROI inside the 90% interval in **93%** of 15 channel-simulation cases |

**Caveat:** a regression with no media terms forecasts almost as well (4.7% MAPE), because
competitor/market sales drive most week-to-week revenue in this dataset. So forecast accuracy alone
can't prove the attribution is right. That's why the parameter-recovery test is included.

## Scoring the model against the truth: UK fund marketing data from Inflow

Real MMMs can never be checked against the right answer. Here they can. [Inflow](https://github.com/AlexxAnthony/inflow)
is a lakehouse I built on Azure Databricks for a (simulated) UK asset manager marketing funds to
financial advisers. It cleans ad, email, web and dealing data into a weekly modelling table
(`gold.mmm_weekly`, 104 weeks), and its simulator records how much each channel really drove.
Adstock reads that table directly (`python scripts/fit_inflow.py`).

**What I found, across four runs (all kept in `artifacts/inflow/`):**

| Run | Media share of subscriptions *(true: 32%)* | Mean ROI error | Truth inside 90% interval |
|---|---:|---:|---:|
| Last-touch attribution (from Inflow) | - | 103% | - |
| MMM, uncalibrated | 66% | 108% | 5 of 5 |
| MMM, modelling deal count instead of £ | 77% | 126% | 5 of 5 |
| MMM + LinkedIn lift test | 58% | 112% | 5 of 5 |
| **MMM + LinkedIn and Google lift tests** | **37%** | **63%** | **5 of 5** |

1. **Uncalibrated, the model gives marketing double the credit it deserves** (66% vs 32%). Fund
   marketing budgets ramp up in ISA season, exactly when adviser demand rises anyway (spend vs
   ISA season correlation 0.68), and always-on channels look like constant baseline demand. The
   model can't separate the two, so it estimates 13 baseline deals a week when the truth is 33.
   Modelling deal count instead of pounds made no difference, which ruled out noise as the cause.
2. **Its intervals were honest, though.** The true ROI was inside the 90% interval for every channel,
   and it ranked channels far better than last-touch (rank correlation 0.9 vs 0.3). Uncertain, but not
   confidently wrong.
3. **One experiment isn't enough when channels move together.** LinkedIn and Google spend correlate
   at 0.92. Calibrating LinkedIn alone just pushed the excess credit onto Google (3.7x too high).
4. **Testing both fixes the picture.** With simulated geo lift tests on LinkedIn and Google (25%
   measurement error, fed in as a likelihood on ROI), media share falls to 37%, Google's ROI error
   drops from +220% to +2%, and average error nearly halves:

| Channel | True ROI | MMM + 2 lift tests (90% interval) | Last-touch |
|---|---:|---:|---:|
| LinkedIn | £57 | £46 (£29-£64) | £50 |
| Google Search | £56 | **£58 (£34-£82)** | £146 |
| Display | £23 | £58 (£4-£182) | £79 |
| Trade press | £48 | £68 (£4-£225) | £16 |
| Webinars | £166 | £331 (£40-£895) | £111 |

*£ of gross fund subscriptions per £1 of media spend, Nov 2024 - Oct 2026.*

**Takeaway for a marketing team:** use the MMM to decide *which channels to test*, and feed
test results back in. Uncalibrated channels (display, trade press, webinars) still have wide intervals,
and the next tests should go there. Forecast accuracy alone proves nothing: on the 13-week holdout the
MMM (18.3% MAPE) is no better than a regression with no media at all (18.3%).

Data note: Inflow's quality rules quarantine whole rows, so about 1% of real spend (rows with corrupt
click counts) never reaches the model. That's small here, but a reminder that data-quality choices are modelling choices.

## Limitations

- MMM is observational. Moves at a guard-rail should be confirmed with a geo-holdout or lift test
- Simulated data illustrates the method, not a real brand
- National level, weekly, constant effects over time. No geo, creative or time-varying ROI
- Forward forecasts assume competitor sales and newsletter volume repeat last year's same weeks

## Project structure

```
src/adstock/
  data.py          load, scale, Fourier seasonality (Robyn + Inflow datasets)
  transforms.py    adstock + saturation (numpy, unit-tested)
  model.py         PyMC model definition and fitting, optional lift-test calibration
  posterior.py     numpy forward model driven by posterior draws
  planner.py       scenario forecasts + budget optimiser
scripts/
  fit_model.py     holdout fit, baselines, full fit -> artifacts/
  recovery_test.py parameter-recovery test -> artifacts/recovery.json
  fit_inflow.py    fit on Inflow fund-marketing data, score vs truth -> artifacts/inflow/
app/               Streamlit dashboard (Home + 5 pages)
artifacts/         saved posterior draws, fitted values, metrics (inflow/ = fund marketing runs)
tests/             unit tests for the transforms
```

## Run it

```bash
pip install -r requirements.txt
streamlit run app/Home.py

# to refit the model (about 3 minutes on a laptop)
pip install -r requirements-model.txt
python scripts/fit_model.py
python scripts/recovery_test.py
pytest tests

# fund marketing data from Inflow, scored against the truth (about 1 minute each)
python scripts/fit_inflow.py
python scripts/fit_inflow.py --lift-test linkedin google_search
```

## Roadmap

- Cross-check against PyMC-Marketing / Google Meridian
- ~~Add lift-test results as ROI priors (calibration)~~ done: `--lift-test` (see Inflow section)
- Dashboard tab for the Inflow fund-marketing model
- Test-planning view: which channel's experiment would shrink the uncertainty most
- Time-varying media effects
- A/B testing and incrementality tab (CUPED, uplift modelling)
