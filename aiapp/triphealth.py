import numpy as np
import pandas as pd


# -------------------------------
# Thresholds / Tunables
# -------------------------------
TEMP_MIN = 2.0     # safe lower temp limit
TEMP_MAX = 8.0     # safe upper temp limit
HUM_MIN = 30.0     # too dry below this
HUM_MAX = 70.0     # too humid above this

CONDENSATION_MARGIN_C = 2.0   # T - dew_point < margin => condensation risk
FOGGING_MARGIN_C = 1.0        # tighter margin => fogging risk
ICING_TEMP_C = 5.0            # low temp for icing risk
ICING_HUM_RH = 85.0           # high RH for icing risk


# -------------------------------
# Helper formulas
# -------------------------------

def compute_dew_point(temp_c, rh):
    """
    Approx dew point formula:
    dew_point ≈ temp – (100 – RH)/5
    """
    return temp_c - (100.0 - rh) / 5.0


def compute_heat_index(temp_c, rh):
    """
    Very rough heat index approximation, good enough for stress indication.
    """
    return temp_c + 0.33 * rh - 0.70


# -------------------------------
# Core Trip Health Analytics
# -------------------------------

def compute_trip_health(df: pd.DataFrame) -> dict:
    """
    Unified Trip Health engine.
    Expects df with columns: Timestamp, Temperature, Humidity.
    Returns:
      - meta
      - temperature_metrics
      - humidity_metrics
      - combined_metrics
      - risks
      - graphs
      - trip_health_score
      - ai_insights (narrative + recommendations)
    """

    df = df.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.sort_values("Timestamp").reset_index(drop=True)

    df["Temperature"] = df["Temperature"].astype(float)
    df["Humidity"] = df["Humidity"].astype(float)

    ts = df["Timestamp"]
    temp = df["Temperature"].to_numpy()
    hum = df["Humidity"].to_numpy()

    n = len(temp)
    if n == 0:
        return {"error": "No data in file"}

    # ---------- Time / sampling ----------
    deltas_sec = ts.diff().dt.total_seconds().dropna()
    if len(deltas_sec) > 0:
        sampling_interval_sec = float(deltas_sec[deltas_sec > 0].median())
    else:
        sampling_interval_sec = None
    sampling_interval_min = sampling_interval_sec / 60.0 if sampling_interval_sec else None

    start_time = ts.iloc[0]
    end_time = ts.iloc[-1]
    duration_hours = (end_time - start_time).total_seconds() / 3600.0

    # ---------- Basic stats ----------
    avg_temp = float(np.mean(temp))
    min_temp = float(np.min(temp))
    max_temp = float(np.max(temp))
    range_temp = float(max_temp - min_temp)
    std_temp = float(np.std(temp, ddof=0))

    avg_hum = float(np.mean(hum))
    min_hum = float(np.min(hum))
    max_hum = float(np.max(hum))
    range_hum = float(max_hum - min_hum)
    std_hum = float(np.std(hum, ddof=0))

    # ---------- Stability indices ----------
    temp_stability_index = float(100.0 - std_temp * 10.0)   # penalise variability
    hum_stability_index = float(100.0 - std_hum * 5.0)      # humidity allowed a bit more spread
    temp_stability_index = max(0.0, min(100.0, temp_stability_index))
    hum_stability_index = max(0.0, min(100.0, hum_stability_index))

    combined_stability_index = float((temp_stability_index + hum_stability_index) / 2.0)

    # ---------- Threshold excursions ----------
    temp_high_mask = temp > TEMP_MAX
    temp_low_mask = temp < TEMP_MIN
    hum_high_mask = hum > HUM_MAX
    hum_low_mask = hum < HUM_MIN

    temp_high_count = int(temp_high_mask.sum())
    temp_low_count = int(temp_low_mask.sum())
    hum_high_count = int(hum_high_mask.sum())
    hum_low_count = int(hum_low_mask.sum())

    total_points = n

    temp_excursion_points = temp_high_count + temp_low_count
    hum_excursion_points = hum_high_count + hum_low_count

    temp_excursion_pct = float(temp_excursion_points / total_points * 100.0)
    hum_excursion_pct = float(hum_excursion_points / total_points * 100.0)

    # ---------- Dew point / derived metrics ----------
    dew_point = compute_dew_point(temp, hum)
    heat_index = compute_heat_index(temp, hum)

    condensation_mask = (temp - dew_point) < CONDENSATION_MARGIN_C
    condensation_risk_pct = float(condensation_mask.sum() / total_points * 100.0)

    fogging_mask = np.abs(temp - dew_point) < FOGGING_MARGIN_C
    fogging_risk_pct = float(fogging_mask.sum() / total_points * 100.0)

    icing_mask = (temp < ICING_TEMP_C) & (hum > ICING_HUM_RH)
    icing_risk_pct = float(icing_mask.sum() / total_points * 100.0)

    # ---------- Correlation / drift ----------
    if n > 1:
        corr_temp_hum = float(np.corrcoef(temp, hum)[0, 1])
        x = np.arange(n)
        slope_temp, _ = np.polyfit(x, temp, 1)
        slope_hum, _ = np.polyfit(x, hum, 1)
    else:
        corr_temp_hum = 0.0
        slope_temp = 0.0
        slope_hum = 0.0

    # ---------- Micro-climate events (joint spikes) ----------
    if n > 1:
        temp_diff = np.abs(np.diff(temp))
        hum_diff = np.abs(np.diff(hum))
        joint_spike_idx = np.where((temp_diff > 1.5) & (hum_diff > 5.0))[0]
        micro_climate_events = [
            {
                "time": ts.iloc[i + 1].isoformat(),
                "temp_delta": float(temp[i + 1] - temp[i]),
                "hum_delta": float(hum[i + 1] - hum[i]),
            }
            for i in joint_spike_idx
        ]
    else:
        micro_climate_events = []

    # ---------- Trip Health Scoring (0–100) ----------
    # Start at 100 and subtract penalties
    score = 100.0

    # 1) Temperature stability & excursions
    score -= max(0.0, (100.0 - temp_stability_index) * 0.3)
    score -= temp_excursion_pct * 0.3

    # 2) Humidity stability & excursions
    score -= max(0.0, (100.0 - hum_stability_index) * 0.2)
    score -= hum_excursion_pct * 0.2

    # 3) Environment risks
    score -= condensation_risk_pct * 0.1
    score -= fogging_risk_pct * 0.05
    score -= icing_risk_pct * 0.1

    # 4) Drift penalties (rising temperature / humidity)
    if slope_temp > 0:
        score -= min(slope_temp * 5.0, 10.0)
    if slope_hum > 0:
        score -= min(slope_hum * 3.0, 10.0)

    # 5) Micro-climate disturbances
    score -= min(len(micro_climate_events) * 1.0, 15.0)

    trip_health_score = float(max(0.0, min(100.0, score)))

    # ---------- Graph data ----------
    graphs = {
        "time_series": {
            "timestamps": [t.isoformat() for t in ts],
            "temperature": temp.astype(float).tolist(),
            "humidity": hum.astype(float).tolist(),
            "dew_point": dew_point.astype(float).tolist(),
            "heat_index": heat_index.astype(float).tolist(),
        },
        "stability": {
            "temp_stability_index": temp_stability_index,
            "hum_stability_index": hum_stability_index,
            "combined_stability_index": combined_stability_index,
        },
    }

    # ---------- AI-style narrative ----------
    narrative = []

    narrative.append(
        f"Average temperature was {avg_temp:.2f}°C "
        f"(min {min_temp:.2f}°C, max {max_temp:.2f}°C)."
    )
    narrative.append(
        f"Average humidity was {avg_hum:.1f}% "
        f"(min {min_hum:.1f}%, max {max_hum:.1f}%)."
    )

    narrative.append(
        f"Temperature stability index: {temp_stability_index:.1f}/100, "
        f"Humidity stability index: {hum_stability_index:.1f}/100."
    )

    if temp_excursion_pct == 0:
        narrative.append("No temperature excursions outside the safe range.")
    else:
        narrative.append(
            f"Temperature was outside [{TEMP_MIN}°C, {TEMP_MAX}°C] for "
            f"{temp_excursion_pct:.1f}% of the trip."
        )

    if hum_excursion_pct == 0:
        narrative.append("No humidity excursions outside the target band.")
    else:
        narrative.append(
            f"Humidity was outside [{HUM_MIN}%, {HUM_MAX}%] for "
            f"{hum_excursion_pct:.1f}% of the trip."
        )

    if condensation_risk_pct > 0:
        narrative.append(
            f"Condensation risk detected for {condensation_risk_pct:.1f}% of the time."
        )
    if fogging_risk_pct > 0:
        narrative.append(
            f"Fogging risk conditions occurred for {fogging_risk_pct:.1f}% of the time."
        )
    if icing_risk_pct > 0:
        narrative.append(
            f"Icing risk (cold & very humid) detected for {icing_risk_pct:.1f}% of the time."
        )

    if corr_temp_hum > 0.5:
        narrative.append(
            "Temperature and humidity are strongly positively correlated; "
            "rising temperature tends to increase humidity."
        )
    elif corr_temp_hum < -0.5:
        narrative.append(
            "Temperature and humidity are strongly negatively correlated; "
            "cooling appears to dry the environment."
        )
    else:
        narrative.append("Temperature–humidity correlation is weak.")

    if micro_climate_events:
        narrative.append(
            f"{len(micro_climate_events)} micro-climate disturbance events detected "
            "(likely door opening, loading/unloading, or airflow issues)."
        )

    narrative.append(f"Overall Trip Health Score: {trip_health_score:.1f}/100.")

    # ---------- Recommendations ----------
    recommendations = []

    if temp_excursion_pct > 5 or hum_excursion_pct > 5:
        recommendations.append(
            "Review loading/unloading and door discipline around excursion periods."
        )

    if condensation_risk_pct > 5:
        recommendations.append(
            "Reduce humidity or increase insulation/airflow to lower condensation risk."
        )

    if icing_risk_pct > 2:
        recommendations.append(
            "Inspect defrost cycles and airflow; icing can damage product and equipment."
        )

    if temp_stability_index < 70:
        recommendations.append(
            "Temperature control is weak; verify setpoint, compressor performance, and airflow."
        )

    if hum_stability_index < 70:
        recommendations.append(
            "Humidity control is weak; check sealing, moisture ingress, or dehumidification."
        )

    if not recommendations:
        recommendations.append(
            "Trip conditions are generally healthy; maintain current settings and practices."
        )

    return {
        "meta": {
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "duration_hours": duration_hours,
            "total_readings": n,
            "sampling_interval_min": sampling_interval_min,
        },
        "temperature_metrics": {
            "avg_c": avg_temp,
            "min_c": min_temp,
            "max_c": max_temp,
            "range_c": range_temp,
            "std_dev_c": std_temp,
            "stability_index": temp_stability_index,
            "excursion_pct": temp_excursion_pct,
            "safe_range": [TEMP_MIN, TEMP_MAX],
        },
        "humidity_metrics": {
            "avg_rh": avg_hum,
            "min_rh": min_hum,
            "max_rh": max_hum,
            "range_rh": range_hum,
            "std_dev_rh": std_hum,
            "stability_index": hum_stability_index,
            "excursion_pct": hum_excursion_pct,
            "safe_range": [HUM_MIN, HUM_MAX],
        },
        "combined_metrics": {
            "combined_stability_index": combined_stability_index,
            "correlation_temp_humidity": corr_temp_hum,
        },
        "risks": {
            "condensation_risk_pct": condensation_risk_pct,
            "fogging_risk_pct": fogging_risk_pct,
            "icing_risk_pct": icing_risk_pct,
            "micro_climate_events": micro_climate_events,
        },
        "graphs": graphs,
        "trip_health_score": trip_health_score,
        "ai_insights": {
            "narrative": narrative,
            "recommendations": recommendations,
        },
    }
