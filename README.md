# HK Sushiro Queue Collector & Wait-Time Predictor

Local Docker + Postgres poller that snapshots every Hong Kong Sushiro store’s queue state from the unofficial **SUSHI-PASS** APIs, paired with a live **quantile ML wait-time & ticket ETA predictor** (`FastAPI` + mobile web UI).

- **GitHub:** https://github.com/ay5lee/sushiro-queue-collector
- **Poller image:** `ghcr.io/ay5lee/sushiro-queue-collector`
- **Predictor image:** `ghcr.io/ay5lee/sushiro-queue-collector-predictor`
- **Design doc & benchmark results:** [`docs/wait-time-prediction-design.md`](docs/wait-time-prediction-design.md)

## Terms / caveats

- Endpoints are SUSHI-PASS app backends, **not** a public product API. They can change, throttle, or break without notice.
- Polling may conflict with Sushiro / SUSHI-PASS terms. Use for **personal / research** only. Do not scrape aggressively or redistribute as an official feed.
- Wait times and called numbers reflect whatever the app exposes at poll time — not ground-truth seating.

## Quick start (Mac)

```bash
git clone https://github.com/ay5lee/sushiro-queue-collector.git
cd sushiro-queue-collector
cp .env.example .env
docker compose up --build
```

- Postgres: `localhost:5432` (user/pass/db from `.env`)
- Poller: structured JSON logs on stdout; schema applied on startup
- Default cadence: **60s** full sweeps, concurrency **4**, polite backoff on 429/5xx

Stop with `Ctrl+C` or `docker compose down`. Data persists in the `sushiro_pgdata` volume.

Smoke outside store hours (Asia/Hong_Kong): set `FORCE_POLL=1` in `.env`.

API mapping only (no Docker):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/smoke_api_map.py
```

## What it collects

| Table | Role |
|-------|------|
| `stores` | Upserted from `storelist` (metadata + last raw JSON) |
| `queue_snapshots` | Append-only polls (`wait_minutes`, `queue_number`, `called_number`, `raw_json`) |

Schema: [`sql/001_schema.sql`](sql/001_schema.sql). Wait baselines (additive view): [`sql/002_wait_baselines.sql`](sql/002_wait_baselines.sql).

### Field mapping (live API + OSS)

| Snapshot column | Source | Notes |
|-----------------|--------|-------|
| `wait_minutes` | `storelist[].wait` | Estimated wait minutes. Refreshed each sweep via one storelist call. |
| `called_number` | max walk-in base from `groupqueues` arrays (`storeQueue`, `boothQueue`, `counterQueue`, `mixedQueue`, …) | Ticket strings like `"74"` / `"74-1"`. Bases ≥ 1000 treated as reservation and skipped (same heuristic as scmlewis/sushiro-hk-live). |
| `queue_number` | derived: `called_number + waitingGroup` when both known | **Last issued is not a dedicated API field.** Approximation only; full payloads always in `raw_json`. |
| `group_key` | `"walkin"` | Per party-size rows deferred; all queue arrays kept in `raw_json`. |

Store metadata: `id` → `store_id`, `name` → `name_zh`, `nameEn` → `name_en`, `region`/`area`, lat/lng, `address`.

References (mapping only): [scmlewis/sushiro-hk-live](https://github.com/scmlewis/sushiro-hk-live), [angus6b23/sushiro-vue](https://github.com/angus6b23/sushiro-vue).

### Store hours

`storelist` has **no per-store opening hours**. The poller uses a configurable HK default window (`DEFAULT_OPEN_TIME` / `DEFAULT_CLOSE_TIME`, default **10:30–22:00** Asia/Hong_Kong) and optional `STORE_HOURS_JSON` overrides. Outside that window it **pauses** overnight (unless `FORCE_POLL=1`). Stores with an active queue (`wait`/`waitingGroup` > 0) are still swept even if slightly outside the static table.

## Layout

```
.
├── Dockerfile
├── docker-compose.yml         # local Postgres + build
├── .env.example
├── requirements.txt
├── sql/
│   ├── 001_schema.sql
│   └── 002_wait_baselines.sql # store×DOW×hour median/p75 view
├── poller/                    # python -m poller
├── scripts/
│   ├── smoke_api_map.py
│   └── wait_baseline.py       # expected wait + leave-by CLI
├── deploy/
│   ├── portainer-stack.yml    # Portainer / GHCR stack
│   └── portainer.env.example
└── .github/workflows/
    ├── ci.yml
    └── docker-publish.yml     # → ghcr.io/ay5lee/sushiro-queue-collector
```

## GHCR + Portainer

On push to `main` (and tags `v*`), [`.github/workflows/docker-publish.yml`](.github/workflows/docker-publish.yml) builds and pushes:

- `ghcr.io/ay5lee/sushiro-queue-collector:latest` (main)
- semver tags from `v*`
- `sha-…` tags

**Portainer (GitOps — two independent stacks so UI/ML redeploys never interrupt data collection):**

1. **Stack 1 — Collector (`db` + `poller`):**
   - Create a stack from the Git repo with **Compose path** `deploy/portainer-stack.yml`.
   - Paste env vars from [`deploy/portainer.env.example`](deploy/portainer.env.example) (change `POSTGRES_PASSWORD` / `DATABASE_URL`).
   - Creates the shared private Docker network `sushiro_net` (Postgres reachable as `sushiro-db`).
2. **Stack 2 — Predictor & Web UI (`predictor`):**
   - Create a second stack from the same Git repo with **Compose path** `deploy/portainer-predictor-stack.yml`.
   - Paste env vars from [`deploy/portainer-predictor.env.example`](deploy/portainer-predictor.env.example) (matching `DATABASE_URL` password).
   - Redeploying Stack 2 updates the API/UI on port `8123` without restarting Postgres or the poller.
3. If either GHCR package is private, register `ghcr.io` with a PAT that has `read:packages` (or mark them public in GitHub → Packages).

## Wait baselines (v1)

Read-only first cut: **median** and **p75** of `wait_minutes` from `queue_snapshots`, bucketed by `store_id` × weekday (`EXTRACT(DOW)`, Sunday=0) × hour in **Asia/Hong_Kong**. Rows with `error IS NOT NULL` or `wait_minutes IS NULL` are excluded. Leave-by is a simple helper:

`leave_at ≈ target_arrive − travel_minutes − expected_wait`

**Caveats:** a few days of polls → rough / noisy buckets (sparse evenings, holidays, store events). This is not a model — just historical percentiles. Empty buckets print `baseline=none`.

### Apply the view (Portainer / local Postgres)

From a machine that can reach the Postgres published by the stack (Portainer host port or `docker exec` into the db container):

```bash
# Example: local compose / Portainer-published 5432
export DATABASE_URL=postgresql://sushiro:CHANGE_ME@127.0.0.1:5432/sushiro_queue
psql "$DATABASE_URL" -f sql/002_wait_baselines.sql

# Or via the CLI (creates/replaces the view, then looks up):
python scripts/wait_baseline.py --store-id 7 --apply-view
```

Ad-hoc:

```sql
SELECT * FROM wait_baselines
WHERE store_id = '7' AND dow = 5 AND hour = 19;
```

### Expected wait + leave-by CLI

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export DATABASE_URL=postgresql://sushiro:CHANGE_ME@127.0.0.1:5432/sushiro_queue

# Expected wait for store 7 at now (HKT)
python scripts/wait_baseline.py --store-id 7

# Leave-by: arrive 19:00 HKT, 25 min travel (uses median; add --p75 for p75)
python scripts/wait_baseline.py --store-id 7 --travel-minutes 25 --arrive 19:00

# Explicit local datetime for the bucket
python scripts/wait_baseline.py --store-id 7 --at 2026-11-27T19:30:00+08:00
```

The CLI runs the same aggregation inline, so it works even if you have not applied the view yet.

## Config

See [`.env.example`](.env.example). Important knobs:

| Variable | Default | Meaning |
|----------|---------|---------|
| `SWEEP_INTERVAL_SECONDS` | `60` | Full sweep cadence |
| `CONCURRENCY` | `4` | In-flight `groupqueues` requests (3–5 recommended) |
| `MAX_REQUESTS_PER_MINUTE` | `90` | Hard ceiling |
| `DEFAULT_OPEN_TIME` / `DEFAULT_CLOSE_TIME` | `10:30` / `22:00` | HK poll window |
| `FORCE_POLL` | `0` | Ignore hours gate (smoke only) |

## Wait-Time Predictor (v2)

The `predictor` service trains a quantile `HistGradientBoostingRegressor` (`minutes_per_group` target + conformal calibration) on your Postgres `queue_snapshots` and serves live **P20 / P50 / P80** wait estimates and personal ticket ETAs.

- **Web dashboard:** `http://<host>:8123/` (filter stores, tap any store to **Plan a Visit** or check your walk-in ticket number)
- **JSON API:**
  - `GET /stores` — all active stores with live predicted wait vs. app estimate
  - `GET /stores/{store_id}/predict` — walk-in wait if joining now
  - `GET /stores/{store_id}/predict?ticket=120` — personal ticket-holder ETA in HKT
  - `GET /stores/{store_id}/plan?target_time=19:30&day=sat` — **Visit Planner**: recommends when to take a ticket + daily wait curve
  - `GET /health` — model status, training dates, and calibration metrics
  - `POST /retrain` — trigger a manual background retrain
- **Auto-retrain:** Trains automatically on cold start if `models/wait_model.joblib` is missing, and retrains nightly at `03:00` HKT (`RETRAIN_HOUR_HK`).
- **Offline EDA & benchmark scripts:**
  - `python scripts/eda_wait_audit.py` — data quality audit + Baseline 0/1 benchmark
  - `python -m predictor.train --val-days 3 --cal-days 2` — chronological validation benchmark

Full architecture, feature list, and held-out validation results: [`docs/wait-time-prediction-design.md`](docs/wait-time-prediction-design.md).

## License / ownership

Personal research collector for Adrian Lee — Project **Sushiro Predictive Ticketing**. Not affiliated with Food & Life Companies / Sushiro.
