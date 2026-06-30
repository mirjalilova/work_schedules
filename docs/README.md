# Operator Demand Forecast & Shift Scheduler

Forecasts hourly call-center workload for the next month, converts it into the
number of operators required per hour, and builds a monthly shift schedule
(roster) per branch — visualized in a small web dashboard.

The whole system is **offline-trained and file-driven**: Python scripts produce
two JSON files, and a Go server only reads those files. There is no auto-retraining.

---

## Data flow

```
            train_predict.py                 scheduler.py
 upstream API ───────────────▶ predictions.json ──────────▶ schedule.json
 (Mar–May hourly data)         (June hourly forecast)        (June roster)
                                       │                          │
                                       └──────────┬───────────────┘
                                                  ▼
                                           main.go (Go server)
                                                  ▼
                                        static/index.html (dashboard)
```

1. **`train_predict.py`** — pulls historical hourly data from the upstream API,
   trains a model, and writes the June forecast to `predictions.json`.
2. **`scheduler.py`** — reads `predictions.json` and writes a monthly shift
   roster per branch to `schedule.json`.
3. **`main.go`** — serves both JSON files over a small HTTP API and hosts the
   dashboard. It never trains anything; it only reads the files (re-read on every
   request, so no restart is needed after regenerating them).
4. **`static/index.html`** — dashboard with a **Forecast** tab and a **Schedule** tab.

---

## Files

| File | Role |
|------|------|
| `train_predict.py` | Forecast model → `predictions.json` |
| `scheduler.py` | Shift scheduler → `schedule.json` |
| `main.go`, `go.mod` | Go backend + static file server |
| `static/index.html` | Dashboard (Forecast + Schedule tabs) |
| `branches.json` | Branch → group-name mapping (also priority/required) |
| `predictions.json` | Generated: hourly June forecast per branch |
| `schedule.json` | Generated: monthly roster per branch |
| `operator_forecast_improved.ipynb` | Analysis: model comparison (GBM vs Prophet vs baselines) |
| `forecast_operators.ipynb` | Analysis: first forecasting notebook |

---

## How to run

```bash
# 1. Forecast (requires the upstream API token)
KONTAKT_API_TOKEN=<token> python3 train_predict.py     # -> predictions.json

# 2. Build the monthly roster
python3 scheduler.py                                   # -> schedule.json

# 3. Serve the dashboard
go run .                                               # http://localhost:8080
```

Dependencies: Python with `pandas`, `numpy`, `scikit-learn`, `scipy`, `requests`
(`prophet` only for the analysis notebook); Go 1.21+.

Environment variables:
- `KONTAKT_API_TOKEN` — bearer token for the upstream API (never hardcoded).
- `ADDR` — server listen address (default `:8080`).

---

## Forecasting model (`train_predict.py`)

Per branch, all of the branch's group names are sent to the API and the hourly
rows are aggregated. The model is a **HistGradientBoostingRegressor** (GBM) on
calendar + Fourier features (hour-of-day, day-of-week, weekend flag, linear
trend, daily and weekly Fourier terms), trained on a log-transformed target.

Two quantities are forecast with the same GBM architecture:

1. **Demand** = `served_total + missed_calls` — the calls offered to agents, i.e.
   what must be staffed for. (`ivr_failed` is excluded — those are lost in the IVR,
   not the call center's fault.) Forecasting demand, not just answered calls, is
   what lets the staffing drive missed calls toward zero.
2. **AHT** (average handle time, minutes/call) — forecast per hour and clipped to a
   sane range.

Required operators are then a **deterministic formula**, never predicted:

```
call_min  = demand × AHT          (total talk minutes that hour)
operators = ceil(call_min / 50)   (one operator handles 50 of 60 minutes per hour)
```

Each forecast also carries an **80% prediction band** (`operators_low` /
`operators_high`), sized from rolling-backtest residuals.

Outbound-only branches (no inbound demand) fall back to forecasting served talk
minutes directly.

> Model choice is backed by `operator_forecast_improved.ipynb`: on the same data,
> the GBM beat Prophet and the naive baselines.

---

## Shift scheduler (`scheduler.py`)

Turns the hourly operator forecast into a monthly roster of generic operators
(`Operator 1, 2, …`). Coverage target is `operators_high` (the 80% band).

**Shifts**
- 8h and 9h sliding day shifts (starts 06:00–18:00).
- 12h shifts `08-20` (day) and `20-08` (night) for branches that need night coverage.

**Per branch**
1. If there is deep-night demand (03:00–05:00), size a 12h day/night rotation to the
   peak night load.
2. Cover the remaining hourly demand with the cheapest mix of 8h/9h day shifts,
   chosen by an integer program (`scipy.milp`).
3. Roster operators:
   - **Day shifts** — regular weekly **5-on / 2-off** patterns (each operator works
     the same 5 days every week, 2 consecutive days off).
   - **12h shifts** — the 4-day cycle `[day, night, off, off]`, phased so each day has
     the required number on `08-20` and on `20-08`.

The output guarantees, for every hour of every day, that operators on shift ≥
forecast demand, while respecting the rest rules.

---

## API endpoints (`main.go`)

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/branches` | Branch list + forecast summary (calls, avg/peak operators) |
| GET | `/api/predict?branch=X` | Hourly June forecast for one branch |
| GET | `/api/schedule` | Branch list + roster summary (operator count) |
| GET | `/api/schedule?branch=X` | Monthly roster for one branch |
| GET | `/` | Dashboard (static files) |

---

## Notes & tuning

- **Coverage level** — `USABLE_BAND` in `scheduler.py` selects `operators_high`
  (safe, ~missed→0) or `operators` (expected, ~half the headcount).
- **Operator minute budget** — `USABLE_MIN = 50` (minutes of talk per operator-hour).
- **Forecast/training window** — `TRAIN_FROM/TO`, `PRED_FROM/TO` in `train_predict.py`.
- High-band coverage with block shifts is intentionally generous; expect the
  scheduled operator-hours to exceed the raw demand integral.
- Training is **manual** — rerun `train_predict.py` then `scheduler.py` to refresh.
