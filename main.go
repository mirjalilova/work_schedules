package main

import (
	"encoding/json"
	"log"
	"net/http"
	"os"
	"sort"
)

// Forecast file produced by train_predict.py
const predictionsFile = "predictions.json"

type HourPred struct {
	Datetime      string `json:"datetime"`
	Calls         int    `json:"calls"`
	Operators     int    `json:"operators"`
	OperatorsLow  int    `json:"operators_low"`
	OperatorsHigh int    `json:"operators_high"`
}

type BranchPred struct {
	Groups            []string   `json:"groups"`
	TrainHours        int        `json:"train_hours"`
	TotalCalls        int        `json:"total_calls"`
	AvgOperators      float64    `json:"avg_operators"`
	PeakOperators     int        `json:"peak_operators"`
	PeakOperatorsHigh int        `json:"peak_operators_high"`
	Hours             []HourPred `json:"hours"`
}

type Predictions struct {
	GeneratedAt string                `json:"generated_at"`
	TrainFrom   string                `json:"train_from"`
	TrainTo     string                `json:"train_to"`
	PredFrom    string                `json:"pred_from"`
	PredTo      string                `json:"pred_to"`
	UsableMin   int                   `json:"usable_min"`
	Branches    map[string]BranchPred `json:"branches"`
}

func loadPredictions() (*Predictions, error) {
	data, err := os.ReadFile(predictionsFile)
	if err != nil {
		return nil, err
	}
	var p Predictions
	if err := json.Unmarshal(data, &p); err != nil {
		return nil, err
	}
	return &p, nil
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(v)
}

func writeErr(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}

// GET /api/branches - branch list with a short summary
func handleBranches(w http.ResponseWriter, r *http.Request) {
	p, err := loadPredictions()
	if err != nil {
		writeErr(w, http.StatusServiceUnavailable, "predictions.json not found - run train_predict.py first")
		return
	}
	type item struct {
		Branch        string  `json:"branch"`
		GroupsCount   int     `json:"groups_count"`
		TotalCalls    int     `json:"total_calls"`
		AvgOperators  float64 `json:"avg_operators"`
		PeakOperators int     `json:"peak_operators"`
	}
	out := make([]item, 0, len(p.Branches))
	for name, b := range p.Branches {
		out = append(out, item{name, len(b.Groups), b.TotalCalls, b.AvgOperators, b.PeakOperators})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].PeakOperators > out[j].PeakOperators })
	writeJSON(w, http.StatusOK, map[string]any{
		"generated_at": p.GeneratedAt,
		"train_from":   p.TrainFrom, "train_to": p.TrainTo,
		"pred_from": p.PredFrom, "pred_to": p.PredTo,
		"usable_min": p.UsableMin,
		"branches":   out,
	})
}

// GET /api/predict?branch=XXX - hourly June forecast for one branch
func handlePredict(w http.ResponseWriter, r *http.Request) {
	branch := r.URL.Query().Get("branch")
	if branch == "" {
		writeErr(w, http.StatusBadRequest, "branch parameter is required")
		return
	}
	p, err := loadPredictions()
	if err != nil {
		writeErr(w, http.StatusServiceUnavailable, "predictions.json not found")
		return
	}
	b, ok := p.Branches[branch]
	if !ok {
		writeErr(w, http.StatusNotFound, "branch not found: "+branch)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"branch":    branch,
		"pred_from": p.PredFrom, "pred_to": p.PredTo,
		"usable_min": p.UsableMin,
		"groups":     b.Groups,
		"summary": map[string]any{
			"total_calls": b.TotalCalls, "avg_operators": b.AvgOperators,
			"peak_operators": b.PeakOperators, "peak_operators_high": b.PeakOperatorsHigh,
			"train_hours": b.TrainHours,
		},
		"hours": b.Hours,
	})
}

// ---- Shift schedule (scheduler.py -> schedule.json) ----
const scheduleFile = "schedule.json"

type SchedOperator struct {
	ID    int       `json:"id"`
	Shift string    `json:"shift"`
	Days  []*string `json:"days"`
}

type SchedBranch struct {
	Dates          []string        `json:"dates"`
	NeedsNight     bool            `json:"needs_night"`
	N12            int             `json:"n12"`
	TotalOperators int             `json:"total_operators"`
	Operators      []SchedOperator `json:"operators"`
	DailyOnShift   []int           `json:"daily_on_shift"`
}

type Schedule struct {
	PredFrom string                 `json:"pred_from"`
	PredTo   string                 `json:"pred_to"`
	Branches map[string]SchedBranch `json:"branches"`
}

func loadSchedule() (*Schedule, error) {
	data, err := os.ReadFile(scheduleFile)
	if err != nil {
		return nil, err
	}
	var s Schedule
	if err := json.Unmarshal(data, &s); err != nil {
		return nil, err
	}
	return &s, nil
}

// GET /api/schedule?branch=XXX - monthly roster for one branch
func handleSchedule(w http.ResponseWriter, r *http.Request) {
	branch := r.URL.Query().Get("branch")
	s, err := loadSchedule()
	if err != nil {
		writeErr(w, http.StatusServiceUnavailable, "schedule.json not found - run scheduler.py first")
		return
	}
	if branch == "" {
		// list of branches with a short summary
		type item struct {
			Branch    string `json:"branch"`
			Operators int    `json:"total_operators"`
			Night     bool   `json:"needs_night"`
			N12       int    `json:"n12"`
		}
		out := make([]item, 0, len(s.Branches))
		for name, b := range s.Branches {
			out = append(out, item{name, b.TotalOperators, b.NeedsNight, b.N12})
		}
		sort.Slice(out, func(i, j int) bool { return out[i].Operators > out[j].Operators })
		writeJSON(w, http.StatusOK, map[string]any{
			"pred_from": s.PredFrom, "pred_to": s.PredTo, "branches": out,
		})
		return
	}
	b, ok := s.Branches[branch]
	if !ok {
		writeErr(w, http.StatusNotFound, "branch not found: "+branch)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"branch": branch, "schedule": b})
}

func main() {
	addr := os.Getenv("ADDR")
	if addr == "" {
		addr = ":8080"
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/api/branches", handleBranches)
	mux.HandleFunc("/api/predict", handlePredict)
	mux.HandleFunc("/api/schedule", handleSchedule)
	mux.Handle("/", http.FileServer(http.Dir("static")))

	log.Printf("Server started: http://localhost%s", addr)
	log.Fatal(http.ListenAndServe(addr, mux))
}
