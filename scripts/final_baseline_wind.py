"""Fit and evaluate the final Baseline ODE + high-wind attendance model.

Run from the repository root with ``python scripts/final_baseline_wind.py``.
The wind indicator is 1 when matched class-start wind speed exceeds 20 km/h.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import t
from scipy.optimize import minimize

from compare_single_factors import fit_baseline, load_sessions

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "figures" / "Final_Model"
WIND_THRESHOLD_KMH = 20.0
SENSOR_NOISE_SD = 0.015
MONTE_CARLO_TRIALS = 2000
RANDOM_SEED = 42


def fit_wind_coefficient(sessions, train, baseline):
    """Fit the binary high-wind log-odds adjustment on training counts."""
    wind = (sessions["wind_kmh"].to_numpy(dtype=float) > WIND_THRESHOLD_KMH).astype(float)
    attended = sessions["Attended"].to_numpy(dtype=float)
    total = sessions["Total"].to_numpy(dtype=float)
    baseline_logit = logit(np.clip(baseline, 1e-6, 1 - 1e-6))
    x = wind[train]
    y = attended[train]
    n = total[train]
    offset = baseline_logit[train]

    def loss_and_gradient(coefficients):
        eta = offset + x * coefficients[0]
        probability = expit(eta)
        loss = np.sum(n * np.logaddexp(0, eta) - y * eta)
        gradient = np.array([np.sum(x * (n * probability - y))])
        return float(loss / n.sum()), gradient / n.sum()

    result = minimize(
        loss_and_gradient, np.zeros(1), jac=True, method="BFGS",
        options={"gtol": 1e-9},
    )
    if not result.success and np.linalg.norm(result.jac, ord=np.inf) > 1e-7:
        raise RuntimeError(f"Wind coefficient fit failed: {result.message}")
    return float(result.x[0]), wind


def calculate_metrics(actual, predicted):
    """Return holdout error statistics in percentage points."""
    errors = 100 * (np.asarray(predicted) - np.asarray(actual))
    count = len(errors)
    if count < 2:
        raise ValueError("At least two holdout sessions are required")
    mean_error = float(np.mean(errors))
    sd_error = float(np.std(errors, ddof=1))
    ci_half_width = float(t.ppf(0.975, df=count - 1) * sd_error / np.sqrt(count))
    return {
        "n_test": count,
        "mean_error_pp": mean_error,
        "sd_error_pp": sd_error,
        "mean_error_ci95_lower_pp": mean_error - ci_half_width,
        "mean_error_ci95_upper_pp": mean_error + ci_half_width,
        "MAE_pp": float(np.mean(np.abs(errors))),
        "RMSE_pp": float(np.sqrt(np.mean(errors ** 2))),
    }


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_holdout(sessions, actual, baseline, final_prediction, output):
    test_indices = np.flatnonzero(sessions["Teaching Week Number"].between(9, 10))
    session_indices = np.arange(len(test_indices))
    test_dates = sessions.iloc[test_indices]["session_time"].dt.strftime("%d %b")
    fig, axis = plt.subplots(figsize=(11, 5))
    axis.plot(session_indices, actual * 100, "o-", color="#202a35",
              label="Observed card-tap rate")
    axis.plot(session_indices, baseline[test_indices] * 100, "s--",
              color="#748094", label="Baseline ODE")
    axis.plot(session_indices, final_prediction[test_indices] * 100, "D-",
              color="#0072CE", label="Baseline ODE + high wind")
    axis.set_xticks(session_indices, test_dates, rotation=35, ha="right")
    axis.set_ylabel("Attendance rate (%)")
    axis.set_xlabel("Held-out session (Weeks 9–10)")
    axis.set_title("Final model: Baseline ODE + wind speed > 20 km/h")
    axis.set_ylim(0, 100)
    axis.grid(alpha=0.2)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)


def plot_monte_carlo(sessions, actual, simulated_mean, lower, upper, output):
    x = np.arange(len(sessions))
    split = int(np.flatnonzero(sessions["Teaching Week Number"].ge(9))[0])
    fig, axis = plt.subplots(figsize=(12, 5))
    axis.axvspan(-0.5, split - 0.5, color="#f1f5f9",
                 label="Training weeks (1–8)")
    axis.axvspan(split - 0.5, len(sessions) - 0.5, color="#fef3c7",
                 alpha=0.65, label="Holdout weeks (9–10)")
    axis.fill_between(x, lower * 100, upper * 100, color="#0284c7",
                      alpha=0.23, label="95% Monte Carlo interval")
    axis.plot(x, simulated_mean * 100, color="#0369a1", lw=1.8,
              label="Monte Carlo mean")
    axis.scatter(x, actual * 100, color="#202a35", s=20, zorder=3,
                 label="Observed card-tap rate")
    axis.axvline(split - 0.5, color="#e11d48", ls="--", lw=1)
    axis.set_xlabel("Session sequence (chronological)")
    axis.set_ylabel("Attendance rate (%)")
    axis.set_ylim(0, 100)
    axis.set_title("Monte Carlo simulation: final Baseline ODE + high-wind model")
    axis.grid(alpha=0.2)
    axis.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sessions = load_sessions()
    if "wind_kmh" not in sessions:
        raise ValueError("Matched weather data is missing wind_kmh")
    sessions["wind_kmh"] = pd.to_numeric(sessions["wind_kmh"], errors="coerce")
    if sessions["wind_kmh"].isna().any():
        raise ValueError("Wind speeds are missing or non-numeric")
    weeks = sessions["Teaching Week Number"]
    train = weeks.between(1, 8).to_numpy()
    test = weeks.between(9, 10).to_numpy()
    if train.sum() != 76 or test.sum() != 18 or not np.all(train | test):
        raise ValueError("Expected 76 training sessions (Weeks 1–8) and 18 holdout sessions (Weeks 9–10)")

    ode_parameters, baseline = fit_baseline(sessions, pd.Series(train, index=sessions.index))
    wind_coefficient, high_wind = fit_wind_coefficient(sessions, train, baseline)
    baseline_logit = logit(np.clip(baseline, 1e-6, 1 - 1e-6))
    final_prediction = expit(baseline_logit + wind_coefficient * high_wind)
    actual = (sessions["Attended"] / sessions["Total"]).to_numpy()

    baseline_metrics = calculate_metrics(actual[test], baseline[test])
    final_metrics = calculate_metrics(actual[test], final_prediction[test])
    score_rows = [
        {"model": "Baseline ODE", **baseline_metrics},
        {"model": "Baseline ODE + high wind", **final_metrics},
    ]
    write_csv(
        OUTPUT / "holdout_metrics.csv", score_rows,
        ["model", "n_test", "mean_error_pp", "sd_error_pp",
         "mean_error_ci95_lower_pp", "mean_error_ci95_upper_pp", "MAE_pp", "RMSE_pp"],
    )

    rng = np.random.default_rng(RANDOM_SEED)
    totals = sessions["Total"].to_numpy(dtype=int)
    simulated_counts = rng.binomial(
        n=totals, p=final_prediction, size=(MONTE_CARLO_TRIALS, len(sessions))
    )
    simulated_rates = simulated_counts / totals
    sensor_noise = rng.normal(
        0.0, SENSOR_NOISE_SD, size=(MONTE_CARLO_TRIALS, len(sessions))
    )
    measured_rates = np.clip(simulated_rates + sensor_noise, 0, 1)
    simulated_mean = measured_rates.mean(axis=0)
    simulated_sd = measured_rates.std(axis=0)
    lower, upper = np.percentile(measured_rates, [2.5, 97.5], axis=0)

    session_rows = []
    for i, row in sessions.iterrows():
        session_rows.append({
            "class_id": row["Class Id"],
            "course": row["Course"],
            "date": row["Date String"],
            "start_time": row["Start Time"],
            "teaching_week": int(row["Teaching Week Number"]),
            "attended": int(row["Attended"]),
            "total": int(row["Total"]),
            "actual_rate": float(actual[i]),
            "wind_kmh": float(row["wind_kmh"]),
            "high_wind": int(high_wind[i]),
            "baseline_probability": float(baseline[i]),
            "final_model_probability": float(final_prediction[i]),
            "monte_carlo_mean_rate": float(simulated_mean[i]),
            "monte_carlo_sd_rate": float(simulated_sd[i]),
            "monte_carlo_95_lower": float(lower[i]),
            "monte_carlo_95_upper": float(upper[i]),
            "split": "train" if train[i] else "test",
        })
    write_csv(
        OUTPUT / "session_predictions.csv", session_rows, list(session_rows[0])
    )

    model_parameters = {
        "model": "Baseline ODE + binary high-wind log-odds offset",
        "baseline_ode": {
            "equation": "A(t)=A_eq+(A0-A_eq)*exp(-k*t)",
            "time": "teaching_week - 1",
            "A0": float(ode_parameters[0]),
            "A_eq": float(ode_parameters[1]),
            "k_per_week": float(ode_parameters[2]),
            "fit": "bounded nonlinear least squares on pooled Weeks 1-8 attendance rates",
        },
        "final_model": {
            "equation": "p_i=sigmoid(logit(A(t_i))+beta_wind*I(wind_kmh>20))",
            "wind_threshold_kmh": WIND_THRESHOLD_KMH,
            "wind_coefficient_log_odds": wind_coefficient,
            "wind_odds_ratio": float(np.exp(wind_coefficient)),
            "fit": "binomial negative log-likelihood on Weeks 1-8 attendance counts",
        },
        "data": {
            "sessions": len(sessions),
            "training_sessions": int(train.sum()),
            "holdout_sessions": int(test.sum()),
            "training_high_wind_sessions": int(high_wind[train].sum()),
            "holdout_high_wind_sessions": int(high_wind[test].sum()),
        },
        "monte_carlo": {
            "trials": MONTE_CARLO_TRIALS,
            "random_seed": RANDOM_SEED,
            "attendance_distribution": "Binomial(total_students_i, p_i)",
            "sensor_noise": f"Gaussian N(0,{SENSOR_NOISE_SD}^2) on attendance rate, clipped to [0,1]",
            "interval": "Empirical 2.5th and 97.5th percentiles over Monte Carlo trials",
        },
        "holdout_metrics": final_metrics,
        "interpretation_note": (
            "The wind coefficient is an association in this small observational dataset, "
            "not a causal effect. Feature choice used the same Week 9-10 holdout, so "
            "reported holdout performance is exploratory rather than a final untouched test."
        ),
    }
    with (OUTPUT / "model_parameters.json").open("w", encoding="utf-8") as handle:
        json.dump(model_parameters, handle, indent=2, ensure_ascii=False)

    plot_holdout(
        sessions, actual[test], baseline, final_prediction,
        OUTPUT / "holdout_predictions.png",
    )
    plot_monte_carlo(
        sessions, actual, simulated_mean, lower, upper,
        OUTPUT / "monte_carlo_simulation.png",
    )

    print(f"Sessions: {len(sessions)} (train={train.sum()}, holdout={test.sum()})")
    print(f"High-wind sessions: train={high_wind[train].sum()}, holdout={high_wind[test].sum()}")
    print(f"ODE parameters (A0, A_eq, k): {ode_parameters}")
    print(f"High-wind coefficient: {wind_coefficient:.8f} (OR={np.exp(wind_coefficient):.4f})")
    print(f"Final model holdout metrics (pp): {final_metrics}")
    print(f"Outputs saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
