# need_operators

Operator demand forecast and monthly shift scheduler for a multi-branch call center.

- `train_predict.py` — forecast next-month hourly demand and required operators → `predictions.json`
- `scheduler.py` — build a monthly shift roster per branch → `schedule.json`
- `main.go` + `static/index.html` — Go server and dashboard (Forecast + Schedule tabs)

Quick start:

```bash
KONTAKT_API_TOKEN=<token> python3 train_predict.py
python3 scheduler.py
go run .            # http://localhost:8080
```

Full documentation: [docs/README.md](docs/README.md).
