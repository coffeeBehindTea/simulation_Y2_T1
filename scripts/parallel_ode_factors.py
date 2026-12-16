"""Fit a baseline ODE and independent one-factor attendance models.

Run from the repository root with ``python scripts/parallel_ode_factors.py``.
The source tables are matched by date, course, and morning/afternoon session.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit, minimize
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "figures" / "Parallel_Results"
COURSES = ["COMP0206", "COMP0207", "COMP0208", "COMP0209"]
CUTOFF_HOUR = 12
FACTORS = ["Course", "Sunny", "Rain", "Temperature", "Wind",
           "Afternoon", "Exam_Distance"]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def index_unique(rows, key_fn, label):
    indexed = {}
    for row in rows:
        key = key_fn(row)
        if key in indexed:
            raise ValueError(f"Duplicate {label} join key {key!r}")
        indexed[key] = row
    return indexed


def load_sessions():
    factors = read_csv(DATA / "combined_courses.csv")
    attendance = read_csv(DATA / "RAI_attendance_clean_96.csv")
    weather = read_csv(DATA / "UCL_East_class_weather.csv")
    if len(factors) != 94 or len(attendance) != len(weather):
        raise ValueError(
            "Expected 94 final feature rows and equally sized attendance/weather tables"
        )

    module_to_course = {}
    for row in attendance:
        module = row["Module"]
        course = row["Course"]
        if module in module_to_course and module_to_course[module] != course:
            raise ValueError(f"Inconsistent course mapping for module {module!r}")
        module_to_course[module] = course

    def session_key(row, course):
        hour = int(row["Start Time"].split(":")[0])
        return row["Date String"], course, hour >= CUTOFF_HOUR

    attendance_by_key = index_unique(
        attendance,
        lambda row: session_key(row, row["Course"]),
        "attendance",
    )
    weather_by_key = index_unique(
        weather,
        lambda row: session_key(row, module_to_course[row["Module"]]),
        "weather",
    )

    sessions = []
    seen_class_ids = set()
    for feature_row in factors:
        selected_courses = [course for course in COURSES
                            if feature_row[course] == "1"]
        if len(selected_courses) != 1:
            raise ValueError(
                f"Expected exactly one course indicator for "
                f"{feature_row['course_date']}: {selected_courses}"
            )
        course = selected_courses[0]
        morning, afternoon = int(feature_row["morning"]), int(feature_row["afternoon"])
        if morning + afternoon != 1 or afternoon not in (0, 1):
            raise ValueError(f"Invalid time-of-day flags for {feature_row['course_date']}")

        key = (feature_row["course_date"], course, bool(afternoon))
        if key not in attendance_by_key or key not in weather_by_key:
            raise ValueError(f"Could not match attendance and weather for {key}")
        attendance_row = attendance_by_key[key]
        weather_row = weather_by_key[key]

        attended, total = int(attendance_row["Attended"]), int(attendance_row["Total"])
        rain_flag = weather_row["rain_at_start_hour"].strip().lower()
        if rain_flag not in ("true", "false"):
            raise ValueError(f"Unknown rain_at_start_hour for {key}: {rain_flag!r}")
        rain_mm = float(weather_row["rain"])
        if (rain_mm > 0) != (rain_flag == "true"):
            raise ValueError(f"Rain flag does not match rainfall for {key}")
        if total <= 0 or not 0 <= attended <= total:
            raise ValueError(f"Invalid attendance count for {key}")

        class_id = attendance_row["Class Id"]
        if class_id in seen_class_ids:
            raise ValueError(f"Duplicate attendance Class Id {class_id!r}")
        seen_class_ids.add(class_id)
        start_time = attendance_row["Start Time"]
        sessions.append({
            "course_date": feature_row["course_date"],
            "start_time": start_time,
            "session_time": datetime.strptime(
                f"{feature_row['course_date']} {start_time}", "%Y-%m-%d %H:%M"
            ),
            "course": course,
            "module": attendance_row["Module"],
            "class_id": class_id,
            "teaching_week": int(attendance_row["Teaching Week Number"]),
            "attended": attended,
            "total": total,
            "actual_rate": attended / total,
            "sunny": int(feature_row["sunny"]),
            "rain": int(rain_flag == "true"),
            "rain_mm": rain_mm,
            "temperature": float(feature_row["feels_like_temperature_c"]),
            "wind_kmh": float(weather_row["wind_kmh"]),
            "afternoon": afternoon,
            "classes_until_exam": float(feature_row["classes_until_exam"]),
        })

    if len(sessions) != 94 or len(seen_class_ids) != 94:
        raise ValueError("Expected 94 unique matched attendance sessions")
    sessions.sort(key=lambda row: (row["session_time"], row["course"], row["class_id"]))
    return sessions


def ode(week_offset, a0, aeq, rate):
    return aeq + (a0 - aeq) * np.exp(-rate * week_offset)


def fit_baseline(train):
    weeks = sorted({row["teaching_week"] for row in train})
    weekly_rates = []
    for week in weeks:
        bucket = [row for row in train if row["teaching_week"] == week]
        weekly_rates.append(
            sum(row["attended"] for row in bucket) /
            sum(row["total"] for row in bucket)
        )
    params, _ = curve_fit(
        ode, np.asarray(weeks, dtype=float) - 1, np.asarray(weekly_rates),
        p0=[0.8, 0.3, 0.2], bounds=([0, 0, 0], [1, 1, 2]), maxfev=20000,
    )
    return tuple(float(value) for value in params)


def feature_matrix(rows, factor, centers):
    if factor == "Course":
        return (np.asarray([[float(row["course"] == course) for course in COURSES]
                            for row in rows]), COURSES)
    column = {
        "Sunny": "sunny",
        "Rain": "rain",
        "Temperature": "temperature",
        "Wind": "wind_kmh",
        "Afternoon": "afternoon",
        "Exam_Distance": "classes_until_exam",
    }[factor]
    values = np.asarray([row[column] for row in rows], dtype=float)
    if factor in centers:
        values -= centers[factor]
    return values[:, None], [column]


def fit_factor(train, factor, params, centers):
    matrix, names = feature_matrix(train, factor, centers)
    attended = np.asarray([row["attended"] for row in train], dtype=float)
    totals = np.asarray([row["total"] for row in train], dtype=float)
    base = ode(np.asarray([row["teaching_week"] - 1 for row in train]), *params)
    base_logit = logit(np.clip(base, 1e-7, 1 - 1e-7))

    def loss(coefficients):
        probability = np.clip(
            expit(base_logit + matrix @ coefficients), 1e-12, 1 - 1e-12
        )
        return -float(np.sum(
            attended * np.log(probability) +
            (totals - attended) * np.log(1 - probability)
        ))

    result = minimize(loss, np.zeros(len(names)), method="BFGS",
                      options={"maxiter": 2000, "gtol": 1e-5})
    if not result.success:
        result = minimize(loss, np.zeros(len(names)), method="L-BFGS-B",
                          options={"maxiter": 2000, "ftol": 1e-12})
    if not result.success:
        raise RuntimeError(f"Optimization failed for {factor}: {result.message}")
    return dict(zip(names, (float(value) for value in result.x)))


def predict(rows, factor, coefficients, params, centers):
    base = np.clip(
        ode(np.asarray([row["teaching_week"] - 1 for row in rows]), *params),
        1e-7, 1 - 1e-7,
    )
    if factor == "Baseline":
        return base
    matrix, names = feature_matrix(rows, factor, centers)
    weights = np.asarray([coefficients[name] for name in names])
    return expit(logit(base) + matrix @ weights)


def score_holdout(rows, predictions):
    indices = np.asarray([row["teaching_week"] >= 9 for row in rows])
    actual = np.asarray([row["actual_rate"] for row in rows])[indices]
    predicted = np.asarray(predictions)[indices]
    if not len(actual):
        raise ValueError("No Week 9-10 holdout sessions found")
    errors = actual - predicted
    return float(np.mean(np.abs(errors))), float(np.sqrt(np.mean(errors ** 2)))


def plot_model(rows, kind, prediction, filename, baseline=None):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharey=True)
    test_start = min(
        (row["session_time"] for row in rows if row["teaching_week"] >= 9),
        default=None,
    )
    for axis, course in zip(axes.flat, COURSES):
        indices = [i for i, row in enumerate(rows) if row["course"] == course]
        dates = [rows[i]["session_time"] for i in indices]
        observed = [rows[i]["actual_rate"] for i in indices]
        axis.scatter(dates, observed, s=29, c="#202a35",
                     label="Observed session", zorder=4)
        if baseline is not None:
            axis.plot(dates, [baseline[i] for i in indices], "--",
                      color="#888888", alpha=0.8, label="Baseline ODE")
        axis.plot(dates, [prediction[i] for i in indices], "-o",
                  color="#1976ad", markersize=3.5, linewidth=1.3,
                  label="Model prediction")
        if test_start is not None:
            axis.axvline(test_start, color="#c77746", ls=":", label="Week 9 (test)")
        axis.set_title(course, fontsize=9.5)
        axis.set_ylim(0, 1.04)
        axis.grid(alpha=0.2)
        axis.set_ylabel("Recorded attendance proportion")
        axis.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        axis.tick_params(axis="x", rotation=25)
        axis.legend(fontsize=6.7, loc="best")
    title = "Baseline ODE" if kind == "Baseline" else f"Baseline ODE + {kind} only"
    fig.suptitle(title, fontsize=14)
    fig.text(0.5, 0.01, "Lines connect scheduled sessions; they are not continuous ODE trajectories.",
             ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=[0, 0.025, 1, 0.95])
    fig.savefig(OUTPUT / filename, dpi=190, bbox_inches="tight")
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = load_sessions()
    train = [row for row in rows if row["teaching_week"] <= 8]
    test = [row for row in rows if row["teaching_week"] >= 9]
    if len(train) + len(test) != len(rows) or not train or not test:
        raise ValueError("Expected non-empty training (Weeks 1-8) and test (Weeks 9-10) sets")

    centers = {
        factor: float(np.mean([row[column] for row in train]))
        for factor, column in (("Temperature", "temperature"), ("Wind", "wind_kmh"))
    }
    params = fit_baseline(train)
    predictions, metrics, coefficient_rows = {}, [], []
    model_spec = {
        "model_form": "p = sigmoid(logit(ODE(week-1)) + independent_factor @ beta)",
        "training": "Teaching Weeks 1-8 only",
        "holdout": "Teaching Weeks 9-10 only",
        "ODE": {
            "A0": params[0], "A_eq": params[1], "k": params[2],
            "definition": "A_eq + (A0-A_eq)*exp(-k*(teaching_week-1))",
        },
        "centering": {"Temperature": centers["Temperature"], "Wind": centers["Wind"]},
        "rain_definition": "rain_at_start_hour; checked against start-hour rainfall > 0 mm",
        "wind_definition": "Continuous wind_kmh from the matched class-hour weather row",
        "afternoon_definition": "Class start hour >= 12:00",
        "exam_distance_warning": (
            "classes_until_exam is used as supplied; zero may mean not applicable"
        ),
        "models": {},
        "warning": "Factor models are fit independently; do not add their coefficients together.",
    }

    for kind in ["Baseline", *FACTORS]:
        coefficients = {} if kind == "Baseline" else fit_factor(
            train, kind, params, centers
        )
        predicted = predict(rows, kind, coefficients, params, centers)
        predictions[kind] = predicted
        mae, rmse = score_holdout(rows, predicted)
        metrics.append({
            "model": kind, "MAE": mae, "RMSE": rmse, "n_test": len(test)
        })
        model_spec["models"][kind] = {
            "coefficients": coefficients, "holdout_MAE": mae, "holdout_RMSE": rmse
        }
        for feature, coefficient in coefficients.items():
            coefficient_rows.append({
                "model": kind,
                "feature": feature,
                "coefficient_log_odds": coefficient,
                "exp_coefficient_odds_ratio": float(np.exp(coefficient)),
                "interpretation_unit": (
                    "per 1 C above training mean" if kind == "Temperature" else
                    "per 1 km/h above training mean" if kind == "Wind" else
                    "per 1 additional class" if kind == "Exam_Distance" else
                    "relative to afternoon=0" if kind == "Afternoon" else
                    "relative to feature=0" if kind in ("Sunny", "Rain") else
                    "course-specific offset from shared baseline"
                ),
            })
        plot_model(
            rows, kind, predicted,
            f"{len(metrics):02d}_{kind}_4_courses.png",
            predictions.get("Baseline") if kind != "Baseline" else None,
        )

    output_rows = []
    for index, row in enumerate(rows):
        output_row = {
            key: row[key] for key in (
                "course_date", "start_time", "course", "module", "class_id",
                "teaching_week", "attended", "total", "actual_rate", "sunny",
                "rain", "rain_mm", "temperature", "wind_kmh", "afternoon",
                "classes_until_exam",
            )
        }
        for kind, values in predictions.items():
            output_row[f"prediction_{kind}"] = float(values[index])
        output_row["split"] = "train" if row["teaching_week"] <= 8 else "test"
        output_rows.append(output_row)

    def write_csv(filename, content, fieldnames):
        with (OUTPUT / filename).open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(content)

    write_csv("session_predictions.csv", output_rows, list(output_rows[0]))
    write_csv(
        "parallel_factor_coefficients.csv", coefficient_rows,
        ["model", "feature", "coefficient_log_odds",
         "exp_coefficient_odds_ratio", "interpretation_unit"],
    )
    write_csv(
        "holdout_model_comparison.csv", metrics, ["model", "MAE", "RMSE", "n_test"]
    )
    with (OUTPUT / "model_parameters.json").open("w", encoding="utf-8") as handle:
        json.dump(model_spec, handle, indent=2, ensure_ascii=False)

    figure, axis = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(metrics))
    axis.barh(positions - 0.18, [row["MAE"] for row in metrics], 0.35, label="MAE")
    axis.barh(positions + 0.18, [row["RMSE"] for row in metrics], 0.35, label="RMSE")
    axis.set_yticks(positions, [row["model"] for row in metrics])
    axis.invert_yaxis()
    axis.set_xlabel("Error on held-out individual sessions (lower is better)")
    axis.set_title("Independent-factor models — Weeks 9-10 holdout")
    axis.grid(axis="x", alpha=0.2)
    axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT / "09_Parallel_Model_Comparison.png", dpi=190)
    plt.close(figure)

    print(f"Matched {len(rows)} sessions (train={len(train)}, test={len(test)})")
    print("Sessions by course:", dict(Counter(row["course"] for row in rows)))
    print("Baseline ODE parameters (A0, A_eq, k):", params)
    print(f"Training mean temperature: {centers['Temperature']:.3f} C")
    print(f"Training mean wind speed: {centers['Wind']:.3f} km/h")
    for metric in metrics:
        print(f"{metric['model']:15s} MAE={metric['MAE']:.5f} RMSE={metric['RMSE']:.5f}")
    print("Results saved to:", OUTPUT)


if __name__ == "__main__":
    main()
