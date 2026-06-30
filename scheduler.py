"""
Build a monthly shift schedule per branch from the hourly operator forecast
(predictions.json).

Pipeline per branch:
  1. Decide if the branch needs night coverage (deep-night demand 03:00-05:00).
  2. Night branches: a 12h day/night rotation (08-20 -> 20-08 -> off -> off)
     covers the constant night load and an equal amount of day load.
  3. Cover the remaining hourly demand with sliding 8h and 9h day shifts, choosing
     the cheapest mix per day with an integer program (scipy.milp).
  4. Roster generic operators (Operator 1, 2, ...) across the month:
       - day shifts: regular weekly 5-on / 2-off patterns
       - 12h shifts: the 4-day [day, night, off, off] cycle
  Coverage target = operators_high (80% band).

Output: schedule.json  (consumed by the Go backend / dashboard)
Run:    python3 scheduler.py
"""
import json
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

USABLE_BAND = "operators_high"   # coverage target: operators_high or operators
DAY_STARTS = list(range(6, 19))  # 06..18
NIGHT_HOURS = [3, 4, 5]          # only coverable by the 20-08 night shift


def shift_label(start, length):
    return f"{start:02d}-{(start + length) % 24:02d}"


def covered_hours(start, length):
    return [(start + i) % 24 for i in range(length)]


# Sliding day shifts: both 8h and 9h are available — the LP picks the cheapest mix.
DAY8 = {shift_label(s, 8): covered_hours(s, 8) for s in DAY_STARTS}
DAY9 = {shift_label(s, 9): covered_hours(s, 9) for s in DAY_STARTS}
DAYSHIFTS = {**DAY8, **DAY9}
DAYLEN = {**{k: 8 for k in DAY8}, **{k: 9 for k in DAY9}}
SHIFT_DAY12 = "08-20"
SHIFT_NIGHT12 = "20-08"


def lp_day_shifts(residual):
    """Integer (exact) coverage: how many operators start each day shift so every hour
    is covered, minimizing man-hours. The 8h/9h mix is chosen optimally, and integer
    programming avoids the rounding fragmentation of an LP relaxation."""
    shifts = list(DAYSHIFTS.keys())
    c = np.array([DAYLEN[s] for s in shifts], dtype=float)   # minimize operator-hours
    rows, lb = [], []
    for h in range(24):
        if residual[h] <= 0:
            continue
        rows.append([1.0 if h in DAYSHIFTS[s] else 0.0 for s in shifts])
        lb.append(residual[h])
    if not rows:
        return {s: 0 for s in shifts}
    res = milp(c, constraints=LinearConstraint(np.array(rows), lb, np.inf),
               integrality=np.ones(len(shifts)), bounds=Bounds(0, np.inf))
    x = np.round(res.x).astype(int)
    return {s: int(v) for s, v in zip(shifts, x)}


def roster_weekly(req, ndays):
    """Roster operators on regular weekly 5-on / 2-off patterns.

    There are 7 patterns (offsets): an offset-o operator works day i unless
    (i - o) % 7 in {5, 6}, i.e. works 5 days then rests 2 consecutive days,
    every week. We pick how many operators on each pattern (ILP) so every day's
    demand req[i] is covered. This gives each operator a regular, predictable
    month-long schedule instead of scattered single days."""
    work = [[1 if ((i - o) % 7) < 5 else 0 for i in range(ndays)] for o in range(7)]
    rows, lb = [], []
    for i in range(ndays):
        if req[i] <= 0:
            continue
        rows.append([work[o][i] for o in range(7)])
        lb.append(req[i])
    if not rows:
        return []
    res = milp(np.ones(7), constraints=LinearConstraint(np.array(rows), lb, np.inf),
               integrality=np.ones(7), bounds=Bounds(0, np.inf))
    n = np.round(res.x).astype(int)
    ops = []
    for o in range(7):
        for _ in range(int(n[o])):
            ops.append(["work" if work[o][i] else None for i in range(ndays)])
    return ops


def roster_12h(n12, ndays):
    """4-day cycle [day, night, rest, rest], 4 phases x n12 operators.
    Each day exactly n12 operators are on 08-20 and n12 on 20-08."""
    cycle = [SHIFT_DAY12, SHIFT_NIGHT12, "off", "off"]
    ops = []
    for phase in range(4):
        for _ in range(n12):
            ops.append([cycle[(d - phase) % 4] for d in range(ndays)])
    return ops


def build_branch(branch_hours):
    """branch_hours: list of {datetime, operators_high, ...}. Returns roster + per-day shift counts."""
    by_date = {}
    for h in branch_hours:
        d = h["datetime"][:10]
        hr = int(h["datetime"][11:13])
        by_date.setdefault(d, [0] * 24)[hr] = h[USABLE_BAND]
    dates = sorted(by_date)
    ndays = len(dates)

    # night sizing: constant peak demand over the deep-night hours
    n12 = 0
    for d in dates:
        n12 = max(n12, max(by_date[d][h] for h in NIGHT_HOURS))
    needs_night = n12 > 0

    # per-day day-shift counts on the residual demand
    day_counts = {s: [0] * ndays for s in DAYSHIFTS}
    for di, d in enumerate(dates):
        dem = by_date[d]
        if needs_night:
            # 12h day+night each contribute n12 to their hours
            covered12 = set(covered_hours(8, 12)) | set(covered_hours(20, 12))
            residual = [max(0, dem[h] - n12) if h in covered12 else dem[h] for h in range(24)]
        else:
            residual = list(dem)
        counts = lp_day_shifts(residual)
        for s, v in counts.items():
            day_counts[s][di] = v

    # roster operators
    operators = []
    oid = 0
    if needs_night:
        for sched in roster_12h(n12, ndays):
            oid += 1
            operators.append({"id": oid, "shift": "12h", "days": sched})
    for s in DAYSHIFTS:
        for sched in roster_weekly(day_counts[s], ndays):
            oid += 1
            days = [s if x == "work" else None for x in sched]
            operators.append({"id": oid, "shift": s, "days": days})

    # daily totals for a quick summary
    daily_on = [0] * ndays
    for op in operators:
        for di, v in enumerate(op["days"]):
            if v and v != "off":
                daily_on[di] += 1

    return {
        "dates": dates,
        "needs_night": needs_night,
        "n12": n12,
        "total_operators": len(operators),
        "operators": operators,
        "daily_on_shift": daily_on,
    }


def main():
    pred = json.load(open("predictions.json"))
    out = {"pred_from": pred["pred_from"], "pred_to": pred["pred_to"], "branches": {}}
    for branch, b in pred["branches"].items():
        r = build_branch(b["hours"])
        out["branches"][branch] = r
        print(f"[{branch}] night={r['needs_night']} n12={r['n12']} "
              f"operators={r['total_operators']} (peak on-shift {max(r['daily_on_shift'])})")
    json.dump(out, open("schedule.json", "w"), ensure_ascii=False)
    print(f"\nSaved: schedule.json | branches: {len(out['branches'])}")


if __name__ == "__main__":
    main()
