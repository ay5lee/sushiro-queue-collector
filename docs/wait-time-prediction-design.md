# HK Sushiro Live Wait-Time & Visit Planner — Solution & Design Doc

## 1. Problem Statement

The official SUSHI-PASS app displays a coarse `wait` estimate per Hong Kong Sushiro branch. Across 11 days of 60-second snapshots (`2026-11-24` to `2026-12-04`, 46 stores, 328,933 rows, 0.00% errors), our audit revealed that the app's estimate is systematically miscalibrated:

- **Overall**: MAE **11.5 min** (P90 error **23.0 min**, Bias **+4.4 min**).
- **Time-of-day bias**: Slightly *underestimates* lunch (`-2.0m` bias) and heavily *overestimates* dinner (`18.3m` MAE, `+11.6m` bias) — driven by remote ticket no-shows/abandonment during long evening queues.
- **Long waits (`60m+`)**: MAE **25.8 min** (Bias **+10.2 min**).
- **Branch miscalibration**: Certain branches exhibit extreme constant bias (e.g., Whampoa Fashion World `+51.8m`, Kwun Tong `+46.9m`, New Town Plaza `+31.7m`).

**Goal**: Predict **actual realized walk-in wait time** (with calibrated **P20 / P50 / P80** intervals) for three user workflows:
1. **Live walk-in wait**: *"If I take a ticket at Store X right now, how long will I wait?"*
2. **Ticket-holder ETA**: *"I already hold ticket #N at Store X — when will my ticket be called?"*
3. **Visit Planner (future forecast)**: *"I want to eat at Store X at 19:30 on Saturday (or Christmas Eve) — when should I grab a ticket?"*

---

## 2. Two-Stack System Architecture

The collector and predictor/UI are deployed as **two independent Portainer stacks** connected over a private shared Docker network (`sushiro_net`) so UI/ML redeploys never restart PostgreSQL or interrupt 60-second polling:

```mermaid
flowchart LR
    subgraph Stack1["Stack 1: Collector (deploy/portainer-stack.yml)"]
        API["SUSHI-PASS APIs\n(storelist + groupqueues)"] -->|60s sweeps| Poller["poller\n(lean image)"]
        Poller -->|append-only| PG[("PostgreSQL 16\nsushiro-db")]
    end

    subgraph Stack2["Stack 2: Predictor & UI (deploy/portainer-predictor-stack.yml)"]
        Trainer["predictor.train\n(Model v4 HGBR + CQR\n+ Visit Profiles)"] -->|atomic save| Vol[("sushiro_models\nwait_model.joblib")]
        Server["predictor.serve\n(FastAPI + Mobile UI :8123)"]
        Vol -->|hot-reload| Server
    end

    PG -->|sushiro_net\nnightly 03:00 HKT| Trainer
    PG -->|sushiro_net\nread-only live queries| Server
    Server -->|JSON API + Web UI| User["Phone / Browser"]
```

- **Stack 1 (`deploy/portainer-stack.yml`)**: `db` + `poller` (`ghcr.io/ay5lee/sushiro-queue-collector:latest`). Creates the shared network `sushiro_net` with Postgres reachable as `sushiro-db` (and `db`).
- **Stack 2 (`deploy/portainer-predictor-stack.yml`)**: `predictor` (`ghcr.io/ay5lee/sushiro-queue-collector-predictor:latest`) on `${PREDICTOR_PORT:-8123}:8000` joining external network `sushiro_net`.
- **Self-healing lifecycle**: On startup, if `wait_model.joblib` is missing or has an older feature schema (`version < 4`), `predictor` discards the incompatible bundle (so `/stores` never throws 500 during upgrades), trains asynchronously in a worker thread, and hot-swaps the bundle in memory. Every night at **03:00 HKT**, it retrains on the trailing 60 days and atomically replaces the artifact.

---

## 3. Ground-Truth Label Construction (`predictor/labels.py`)

Because SUSHI-PASS does not expose seating timestamps, ground-truth wait time is derived directly from ticket progression within each `(store_id, hk_date)` session:

1. **Monotonic smoothing**: Compute `called_mono = cummax(called_number)` per store-day. Across 11 days, `called_number` dipped mid-day on only `0.08%` of transitions (128 / 157,516); `cummax` prevents display flickers from breaking forward lookups.
2. **Target ticket**: At snapshot $t$ with `waiting_group > 0`, a walk-in joining now sits at `target_ticket = called_mono[t] + waiting_group`.
3. **Forward lookup**: Binary-search forward in the same store-day for the earliest timestamp $t' \ge t$ where `called_mono[t'] >= target_ticket`:
   $$y_{\text{actual}}(t) = (t' - t)\text{ in minutes}$$
4. **Edge-case hygiene**:
   - **Right-censoring**: Late-evening tickets never reached before closing (`censored`, ~4.0%) are excluded from regression training.
   - **Gap tainting**: Rows where a polling gap `> 5 min` occurred immediately before $t'$ (or `actual_wait > 240m`) are marked `gap_tainted` (~2.7%) and excluded.

**Verification (Store 43 Whampoa)**: Raw snapshot inspection confirmed that on `2026-12-04 13:25 HKT`, `called_number=75`, `waiting_group=19` (target `94`), and `app_wait=40m`; ticket `93` was called at `13:48 HKT` (~24m actual wait). Walk-in arrays (`storeQueue`, `boothQueue`, `mixedQueue`) were consistent and reservation tickets (`>= 1000`, e.g., `8150`) were properly ignored.

---

## 4. Leak-Free Feature Engineering (`predictor/features.py` + `predictor/hk_holidays.py`)

Every feature at timestamp $t$ uses strictly observations at $\le t$ within the same `(store_id, hk_date)` session (verified by unit tests in `tests/test_features.py`). The exact same feature builder powers offline training and live inference.

| Group | Features (24 total in v4) | Rationale |
|---|---|---|
| **Current state** | `waiting_group`, `app_wait_min`, `app_min_per_group`, `called_mono`, `reservation_active` | Captures queue depth, app's own multiplier, daily volume, and active reservation pressure from `raw_json->'groupqueues'`. |
| **Live drain rate** | `drain_rate_5m`, `drain_rate_15m`, `drain_rate_30m`, `drain_rate_60m` | Recent walk-in tickets called per minute ($\Delta \text{called\_mono} / \Delta t$). |
| **Queue momentum** | `wg_delta_5m`, `wg_delta_15m`, `wg_delta_30m`, `arrival_rate_15m`, `arrival_rate_30m`, `app_wait_delta_15m` | Distinguishes surging queues (dinner build-up) from draining queues (post-peak). |
| **Physics prior** | `smoothed_drain_eta_30m` | Bayesian-smoothed Little's Law: $\text{waiting\_group} / \frac{\Delta \text{called}_{30\text{m}} + 5}{\Delta t_{30\text{m}} + 10}$ (never divides by zero or explodes). |
| **Time, store & HK holidays** | `hk_minute_of_day`, `tod_sin`, `tod_cos`, `weekday`, `is_weekend`, `is_public_holiday`, `is_holiday_eve`, `store_id` (categorical) | Built-in 2026–2027 HK General Holidays calendar (`EXTRA_HK_HOLIDAYS` supported). Public holidays are weekend-like all day; holiday eves (`>= 17:00 HKT`) are weekend-like for dinner. |

### Ticket-Holder ETA Inference
For a user holding ticket $T$ when `called_mono` is $C$:
- If $T \le C$: return `already_called` (`0.0m`).
- Otherwise set `tickets_ahead = T - C`, proportionally scale `app_wait_min` by `tickets_ahead / current_waiting_group` (so `app_wait_min` reflects the user's queue position rather than the back of the line), and score with the same model bundle.

---

## 5. Live Wait-Time Model & Benchmark (`predictor/train.py`)

### Modeling Decisions
1. **Scale-invariant target (`minutes_per_group`)**:
   - Predicts $r = \frac{y_{\text{actual}}}{\text{waiting\_group}}$ using `HistGradientBoostingRegressor(loss="quantile")` with `sample_weight = waiting_group`, then multiplies back: $\hat{y} = \text{waiting\_group} \cdot \hat{r}$.
   - Weighting by `waiting_group` makes weighted L1 on $r$ mathematically equivalent to exact MAE / pinball loss in minutes while eliminating tree-leaf compression on 60–120m+ queues.
2. **Normalized Conformalized Quantile Regression (CQR)**:
   - Holds out the most recent `cal_days = 2` chronological days to compute normalized one-sided conformal offsets ($\delta_{\text{lo}}, \delta_{\text{hi}}$) for P20 and P80:
     $$\hat{y}_{\text{P80}}^{\text{cal}} = \hat{y}_{\text{P80}} + \delta_{\text{hi}} \cdot \max(\hat{y}_{\text{P50}}, 5.0)$$

### Held-Out Chronological Validation (`Dec 2 – Dec 4`, `n = 38,411`)

| Metric | Baseline 0: Official App | Model v1 (raw min) | Model v2+ (`rate` + CQR) | Gain vs. App |
|---|---:|---:|---:|---:|
| **Overall MAE** | 11.5m | 6.3m | **5.6m** | **+51.3%** |
| **Overall MedAE** | 5.0m | 4.0m | **3.8m** | +24.0% |
| **Overall P90 Error** | 23.0m | 14.7m | **12.6m** | **+45.2%** |
| **Overall RMSE** | 24.9m | 10.4m | **9.5m** | **+61.8%** |
| **Overall Bias** | +4.4m | -3.5m | **-1.8m** | — |
| **Dinner MAE (`17:30–21:00`)** | 18.3m | 8.8m | **7.4m** | **+59.6%** |
| **Long-wait MAE (`60m+`)** | 25.8m | 15.4m | **11.5m** | **+55.5%** |
| **P80 Coverage (target 80%)** | — | 63.7% | **72.5%** | +8.8 pp |
| **Band `[P20, P80]` (target 60%)** | — | 48.7% | **56.4%** | +7.7 pp |

**Top 5 worst-app branches on held-out validation**:
- Whampoa (43): `53.0m → 5.7m` (**+89.2%**)
- Kwun Tong (31): `48.9m → 5.5m` (**+88.7%**)
- New Town Plaza (35): `34.4m → 6.6m` (**+80.8%**)
- Kowloon Bay Amoy (44): `22.3m → 4.8m` (**+78.4%**)
- Tuen Mun Town Plaza (7): `20.6m → 6.2m` (**+69.7%**)

**Live production calibration (`/health`, 9 fit days + 2 cal days, 46 stores)**:
- `cal_p50_mae`: **4.94 min** · `cal_p80_cov_pct`: **80.0%**

---

## 6. Visit Planner / Future Forecast (`predictor/planner.py`)

To answer *"I want to eat at Store X at 19:30 — when should I take a ticket?"*, each nightly training run builds compact 15-minute empirical wait profiles (`visit_profiles`) stored inside `wait_model.joblib`:

1. **Zero-wait inclusion**: Includes both labeled waits (`waiting_group > 0`) and zero-wait open snapshots (`waiting_group == 0` as `0.0m`) so off-peak afternoons accurately forecast `0 min`.
2. **HK Holiday & Holiday-Eve segmentation**: Maps `(weekday, minute_of_day, hk_date)` into `weekday` vs. `weekend` (Sat/Sun, HK Public Holidays all day, Fri `>= 17:00`, and HK Holiday Eves `>= 17:00`), with light `[0.2, 0.6, 0.2]` smoothing across adjacent 15-minute slots.
3. **Chronological backtest & real-world regime-shift discovery (`scripts/backtest_planner.py`)**:
   - Backtesting on `Dec 2 – Dec 4` uncovered a real **2.5× demand surge** starting Wed Dec 2 (weekday dinner jumped from `22–30m` on Nov 24–Dec 1 to `61–62m` on Dec 2–3, matching weekend levels — consistent with a monthly Sushiro menu launch).
   - While the live ML model adapted immediately (`5.6m` MAE), a static historical curve cannot foresee an unscheduled promo surge. This motivated two same-day adaptations:
4. **Same-Day Live Surge Scaling (`compute_same_day_surge_multiplier`)**:
   - For `day=today`, compares today's realized waits + latest live Model v2 prediction against that store's historical baseline using Bayesian shrinkage toward `1.0` (`prior = 20m`, clamped to `[0.65, 2.2]`) and displays a surge banner when today is significantly busier or quieter than usual.
5. **Live-Anchored Blending (`_blend_live`)**:
   - For `day=today`, anchors `t = now` directly to the live Model v2 `(p20, p50, p80)` prediction and smoothly blends into the historical + surge curve over ~45–90 minutes ($w = e^{-\Delta t / 45}$), scanning only `t >= now`. This guarantees near-term visit plans never contradict the live wait estimate.
6. **Spread-Aware Confidence Badge (`compute_plan_confidence`)**:
   - Combines `sample_days` and `P20–P80` volatility into a `0–100%` score and `HIGH` / `MEDIUM` / `LOW` badge. Backtesting confirmed `HIGH` confidence predictions had ~3× lower MAE than `MEDIUM`.

---

## 7. Serving API & Mobile Web UI (`predictor/serve.py`)

| Endpoint | Purpose |
|---|---|
| `GET /` | Mobile-friendly dashboard (`:8123`): pin favorite stores (`localStorage`), persistent live stats strip (auto-refreshes every 60s), **Plan a Visit** (time + day/date picker, holiday & surge banners, confidence badge, daily wait bar chart), and **Check My Ticket** ETA. |
| `GET /stores` | All active HK stores sorted busiest-first with live P20/P50/P80 wait & HKT ETA. |
| `GET /stores/{store_id}/predict` | Walk-in prediction for one store; pass `?ticket=120` for personal ticket-holder ETA. |
| `GET /stores/{store_id}/plan` | Visit Planner: pass `?target_time=19:30&day=today` (or `mon..sun`, or `date=YYYY-MM-DD`). |
| `GET /health` | Model version, readiness, training dates, store count, and calibration metrics. |
| `POST /retrain` | Trigger an immediate background retrain + atomic hot-reload. |

### CLI Audit & Backtest Tools
- `python scripts/eda_wait_audit.py` — Collection health, `raw_json` audit, and Baseline 0/1 benchmark.
- `python -m predictor.train --val-days 3 --cal-days 2` — Chronological validation benchmark for the live quantile model.
- `python scripts/backtest_planner.py --val-days 3` — End-to-end chronological backtest for the Visit Planner.

---

## 8. Future Roadmap

As more weeks and months of data accumulate:
1. **Recency-weighted Visit Planner profiles**: Decay older weeks slightly once 4+ weeks of data exist so seasonal/menu trends adapt faster.
2. **Weather features**: Incorporate Hong Kong Observatory rainstorm/typhoon signals, which strongly shift mall dining demand.
3. **Party-size / queue-type separation**: Split counter vs. booth wait dynamics for branches where they diverge.
4. **Automated drift tracking**: Persist daily realized vs. predicted MAE to detect if Sushiro changes its app formula or store seating capacity.
