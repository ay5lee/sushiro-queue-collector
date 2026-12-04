# HK Sushiro Live Wait-Time & Ticket ETA Prediction — Solution & Design Doc

## 1. Problem Statement

The official SUSHI-PASS app displays a coarse `wait` estimate per Hong Kong Sushiro branch. Across 11 days of 60-second snapshots (`2026-11-24` to `2026-12-04`, 46 stores, 328,933 rows), our audit revealed that the app's estimate is systematically miscalibrated:

- **Overall**: MAE **11.5 min** (P90 error **23.0 min**, Bias **+4.4 min**).
- **Time-of-day bias**: Slightly *underestimates* lunch (`-2.0m` bias) and heavily *overestimates* dinner (`18.3m` MAE, `+11.6m` bias) — likely due to remote ticket no-shows/abandonment during long evening queues.
- **Long waits (`60m+`)**: MAE **25.8 min** (Bias **+10.2 min**).
- **Branch miscalibration**: Certain branches exhibit extreme constant bias (e.g., Whampoa Fashion World `+51.8m`, Kwun Tong `+46.9m`, New Town Plaza `+31.7m`).

**Goal**: Predict **actual realized walk-in wait time** (with calibrated **P20 / P50 / P80** intervals) for two live user questions:
1. **Walk-in join-now**: *"If I take a ticket at Store X right now, how long will I wait?"*
2. **Ticket-holder ETA**: *"I already hold ticket #N at Store X — when will my ticket be called?"*

---

## 2. System Architecture

```mermaid
flowchart LR
    API["SUSHI-PASS APIs\n(storelist + groupqueues)"] -->|60s sweeps| Poller["poller\n(lean container)"]
    Poller -->|append-only| PG[("PostgreSQL 16\nstores + queue_snapshots")]
    PG -->|nightly 03:00 HKT\n+ cold start| Trainer["predictor.train\n(Model v2 HGBR + CQR)"]
    Trainer -->|atomic save| Vol[("sushiro_models\nwait_model.joblib")]
    PG -->|last 90m snapshots| Server["predictor.serve\n(FastAPI :8000)"]
    Vol -->|hot-reload| Server
    Server -->|JSON API + Web UI| User["Phone / Browser / Client"]
```

- **Separation of concerns**: The `poller` image (`Dockerfile`, ~`requirements.txt` only) remains lean and unaffected by ML dependencies. The `predictor` service (`Dockerfile.predictor`, `requirements-ml.txt`) runs as a sibling container sharing read-only access to PostgreSQL and its own `sushiro_models` volume.
- **Self-healing lifecycle**: On cold start (no `wait_model.joblib`), `predictor` trains asynchronously on Postgres history and hot-swaps the bundle in memory. Every night at **03:00 HKT** (while stores are closed), it retrains on the trailing 60 days and atomically replaces the artifact.

---

## 3. Ground-Truth Label Construction (`predictor/labels.py`)

Because SUSHI-PASS does not expose seating timestamps, ground-truth wait time is derived directly from ticket progression within each `(store_id, hk_date)` session:

1. **Monotonic smoothing**: Compute `called_mono = cummax(called_number)` per store-day. In our 11-day audit, `called_number` dipped mid-day on only `0.08%` of transitions (128 / 157,516); `cummax` prevents display flickers from breaking forward lookups.
2. **Target ticket**: At snapshot $t$ with `waiting_group > 0`, a walk-in joining now sits at `target_ticket = called_mono[t] + waiting_group`.
3. **Forward lookup**: Binary-search forward in the same store-day for the earliest timestamp $t' \ge t$ where `called_mono[t'] >= target_ticket`:
   $$y_{\text{actual}}(t) = (t' - t)\text{ in minutes}$$
4. **Edge-case hygiene**:
   - **Right-censoring**: Late-evening tickets never reached before closing (`censored`, ~4.0% of rows) are excluded from regression training so late queues do not bias predictions downward.
   - **Gap tainting**: If a polling gap `> 5 min` occurred immediately before $t'$ (or `actual_wait > 240m`), the row is marked `gap_tainted` (~2.7%) and excluded.

**Verification (Store 43 Whampoa sanity check)**: Manual inspection of raw snapshots confirmed that on `2026-12-04 13:25 HKT`, `called_number=75`, `waiting_group=19` (target `94`), and `app_wait=40m`; ticket `93` was called at `13:48 HKT` (~24m actual wait). All walk-in queue arrays (`storeQueue`, `boothQueue`, `mixedQueue`) were consistent, and reservation tickets (`>= 1000`, e.g. `8150`) were properly excluded.

---

## 4. Leak-Free Feature Engineering (`predictor/features.py`)

Every feature at timestamp $t$ is computed strictly from observations at $\le t$ within the same `(store_id, hk_date)` session (verified by unit tests in `tests/test_features.py`). The exact same feature builder powers both offline training and live serving.

| Group | Features (22 total) | Rationale |
|---|---|---|
| **Current state** | `waiting_group`, `app_wait_min`, `app_min_per_group`, `called_mono`, `reservation_active` | Captures queue depth, app's own multiplier, daily volume, and active reservation pressure from `raw_json->'groupqueues'`. |
| **Live drain rate** | `drain_rate_5m`, `drain_rate_15m`, `drain_rate_30m`, `drain_rate_60m` | Recent walk-in tickets called per minute ($\Delta \text{called\_mono} / \Delta t$). |
| **Queue momentum** | `wg_delta_5m`, `wg_delta_15m`, `wg_delta_30m`, `arrival_rate_15m`, `arrival_rate_30m`, `app_wait_delta_15m` | Distinguishes surging queues (dinner build-up) from draining queues (post-peak). |
| **Physics prior** | `smoothed_drain_eta_30m` | Bayesian-smoothed Little's Law: $\text{waiting\_group} / \frac{\Delta \text{called}_{30\text{m}} + 5}{\Delta t_{30\text{m}} + 10}$ (never divides by zero or explodes during quiet periods). |
| **Time & store** | `hk_minute_of_day`, `tod_sin`, `tod_cos`, `weekday`, `is_weekend`, `store_id` (categorical) | Learns lunch vs. dinner patterns, Fri-evening/weekend shifts, and per-store seating capacity / no-show rates. |

### Ticket-Holder ETA Inference
For a user holding ticket $T$ when `called_mono` is $C$:
- If $T \le C$: return `already_called` (`0.0m`).
- Otherwise set `tickets_ahead = T - C`, proportionally scale `app_wait_min` by `tickets_ahead / current_waiting_group` (so `app_wait_min` reflects the user's position rather than the back of the line), and run the same model bundle.

---

## 5. Modeling Strategy & Iteration Results (`predictor/train.py`)

### Validation Protocol
Strict **chronological splitting by HK calendar date** (never random splits, which leak adjacent 60-second snapshots):
- **Fit**: `2026-11-24 .. 2026-11-29` (6 days, 88,370 rows)
- **Calibration (CQR)**: `2026-11-30 .. 2026-12-01` (2 days, 21,156 rows)
- **Held-out Validation**: `2026-12-02 .. 2026-12-04` (3 days, 38,411 rows)

### Model v1 → Model v2 Design Decisions
1. **Scale-invariant target (`minutes_per_group`)**:
   - *Model v1* predicted raw `actual_wait_min` directly, which caused tree-leaf compression on long waits (`60m+` bias `-14.7m`).
   - *Model v2* predicts $r = \frac{y_{\text{actual}}}{\text{waiting\_group}}$ using `HistGradientBoostingRegressor(loss="quantile")` with `sample_weight = waiting_group`, then multiplies back: $\hat{y} = \text{waiting\_group} \cdot \hat{r}$. Weighting by `waiting_group` makes weighted L1 on $r$ mathematically equivalent to exact MAE / pinball loss in minutes while allowing clean linear scaling to 60–120m+ queues.
2. **Normalized Conformalized Quantile Regression (CQR)**:
   - *Model v1* had under-covered P80 intervals (`63.7%` vs. 80% target) due to random internal early-stopping splits.
   - *Model v2* disables random early stopping and computes one-sided normalized conformal offsets ($\delta_{\text{lo}}, \delta_{\text{hi}}$) on the chronological `cal` days:
     $$\hat{y}_{\text{P80}}^{\text{cal}} = \hat{y}_{\text{P80}} + \delta_{\text{hi}} \cdot \max(\hat{y}_{\text{P50}}, 5.0)$$

### Held-Out Validation Benchmark (`Dec 2 – Dec 4`, `n = 38,411`)

| Metric | Baseline 0: Official App | Model v1 (raw min) | Model v2 (`rate` + CQR) | Gain vs. App |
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

---

## 6. Visit Planner / Future Forecast (`predictor/planner.py`)

To answer *"I want to eat at Store X at 19:30 on Saturday — when should I take a ticket?"*, the nightly training job builds compact 15-minute empirical wait profiles (`visit_profiles`) stored inside `wait_model.joblib`:

1. **Zero-wait inclusion**: Includes both ground-truth labeled waits (`waiting_group > 0`) **and** zero-wait open snapshots (`waiting_group == 0` as `0.0m`) so off-peak afternoons accurately forecast `0 min` wait.
2. **Day-type segmentation**: Splits into `weekday` (Mon–Thu + Fri before 17:00 HKT) and `weekend` (Fri 17:00+ HKT + Sat–Sun), with automatic fallback to `all` when a slot is sparse, plus light `[0.2, 0.6, 0.2]` smoothing across adjacent 15-minute slots.
3. **Ticket-time inversion**: Scans candidate ticket-taking times $t \le T_{\text{eat}}$ in 5-minute steps to find $t^*$ minimizing $|(t + p_{50}(t)) - T_{\text{eat}}|$, returning the recommended ticket time, expected P20–P80 wait/call window, confidence tier, and a 30-minute daily wait curve for visualization.

---

## 7. Serving API & Deployment (`predictor/serve.py`)

| Endpoint | Purpose |
|---|---|
| `GET /` | Mobile-friendly live dashboard (filter stores, tap any store to **Plan a Visit** or **Check My Ticket**). |
| `GET /stores` | All active HK stores sorted by `waiting_group` with live P20/P50/P80 wait & HKT ETA. |
| `GET /stores/{store_id}/predict` | Walk-in prediction for one store; pass `?ticket=120` for personal ticket-holder ETA. |
| `GET /stores/{store_id}/plan` | Visit Planner: pass `?target_time=19:30&day=sat` (or `today`) to get recommended ticket-taking time + daily curve. |
| `GET /health` | Model readiness, training timestamp, fit/cal date ranges, and calibration metrics. |
| `POST /retrain` | Trigger an immediate background retrain + hot-reload. |

**Docker / Portainer**:
- Published automatically via `.github/workflows/docker-publish.yml` to `ghcr.io/ay5lee/sushiro-queue-collector-predictor:latest`.
- Exposed on `${PREDICTOR_PORT:-8123}` in `docker-compose.yml` and `deploy/portainer-stack.yml`.

---

## 8. Future Roadmap

As more weeks of data accumulate:
1. **Same-day dynamic scaling for Visit Planner**: Adjust today's historical curve up/down based on whether today's live wait is running hotter or cooler than typical for that store and day type.
2. **HK public holiday & weather features**: Flag HK public holidays and heavy rainstorms (which strongly alter mall dining demand).
3. **Party-size / queue-type refinement**: Separate counter vs. booth queue dynamics if divergence appears across specific branches.
4. **Rolling 30-day evaluation dashboard**: Log daily realized vs. predicted MAE to detect drift if Sushiro changes its app formula or store capacity.
