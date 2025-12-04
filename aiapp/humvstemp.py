import numpy as np
import pandas as pd
import math


# -------------------------------
# Helper formulas (no ML needed)
# -------------------------------

def compute_dew_point(temp_c, rh):
    """Approx dew point formula."""
    return temp_c - (100 - rh) / 5.0


def compute_heat_index(temp_c, rh):
    """Simple heat index approximation."""
    return temp_c + 0.33 * rh - 0.70


# ------------------------------------------
# MAIN Combined Analytics: Temp + Humidity
# ------------------------------------------

def compute_temp_humidity_analytics(df: pd.DataFrame) -> dict:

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
        return {"error": "No data"}

    # Sampling
    deltas_sec = ts.diff().dt.total_seconds().dropna()
    sampling_interval_sec = float(deltas_sec[deltas_sec > 0].median()) if len(deltas_sec) else None
    sampling_interval_min = sampling_interval_sec / 60.0 if sampling_interval_sec else None

    # Basic stats
    start_time = ts.iloc[0]
    end_time = ts.iloc[-1]
    duration_hours = (end_time - start_time).total_seconds() / 3600.0

    avg_temp = float(np.mean(temp))
    avg_hum = float(np.mean(hum))

    # Dew point
    dew_point = compute_dew_point(temp, hum)

    # Heat index
    heat_index = compute_heat_index(temp, hum)

    # Condensation risk
    condensation_risk_mask = (temp - dew_point) < 2.0
    condensation_risk_pct = float(condensation_risk_mask.sum() / n * 100.0)

    # Fogging risk (dew point close to ambient)
    fogging_mask = np.abs(temp - dew_point) < 1.0
    fogging_pct = float(fogging_mask.sum() / n * 100.0)

    # Icing risk (low temp & high humidity)
    icing_mask = (temp < 5.0) & (hum > 85.0)
    icing_pct = float(icing_mask.sum() / n * 100.0)

    # Correlation between temperature & humidity
    correlation = float(np.corrcoef(temp, hum)[0, 1])

    # Drift detection
    x = np.arange(n)
    slope_temp, _ = np.polyfit(x, temp, 1)
    slope_hum, _ = np.polyfit(x, hum, 1)

    # Stability indexes
    temp_stability = float(100 - np.std(temp) * 10)
    hum_stability = float(100 - np.std(hum) * 5)
    combined_stability = float((temp_stability + hum_stability) / 2.0)

    # Cooling efficiency under humidity load
    cooling_efficiency = float((temp_stability * 0.6) + (100 - hum_stability) * 0.4)

    # Micro-climate pockets (detect sudden joint change)
    joint_spike = np.where((np.abs(np.diff(temp)) > 1.5) & (np.abs(np.diff(hum)) > 5.0))[0]
    micro_pockets = [
        {"time": ts.iloc[i + 1].isoformat(),
         "temp_delta": float(temp[i + 1] - temp[i]),
         "hum_delta": float(hum[i + 1] - hum[i])}
        for i in joint_spike
    ]

    # Trip Health Score (simple combined metric)
    trip_health = float(
        combined_stability
        - condensation_risk_pct * 0.5
        - icing_pct * 0.3
        - fogging_pct * 0.2
        - max(0, slope_temp) * 2.0
        - max(0, slope_hum) * 2.0
    )
    trip_health = max(0.0, min(100.0, trip_health))

    # Graph outputs
    graph_data = {
        "timestamps": [t.isoformat() for t in ts],
        "temperature": temp.astype(float).tolist(),
        "humidity": hum.astype(float).tolist(),
        "dew_point": dew_point.astype(float).tolist(),
        "heat_index": heat_index.astype(float).tolist(),
    }

    # AI Narrative
    narrative = []

    narrative.append(f"Average temperature was {avg_temp:.2f}°C and humidity {avg_hum:.1f}%.")
    if condensation_risk_pct > 0:
        narrative.append(f"{condensation_risk_pct:.1f}% of the time had condensation risk.")
    if icing_pct > 0:
        narrative.append(f"{icing_pct:.1f}% time in icing risk zone — cold & humid conditions.")
    if fogging_pct > 0:
        narrative.append(f"{fogging_pct:.1f}% time had fogging risk.")
    if correlation > 0.5:
        narrative.append("Strong positive correlation: humidity rises when temperature rises.")
    elif correlation < -0.5:
        narrative.append("Strong negative correlation: humidity drops as temperature increases.")
    else:
        narrative.append("Temperature–humidity correlation is weak.")

    if micro_pockets:
        narrative.append("Multiple micro-climate disturbances detected (likely door-open events).")

    recommendations = []
    if condensation_risk_pct > 10:
        recommendations.append("Reduce humidity or improve insulation to avoid condensation.")
    if icing_pct > 5:
        recommendations.append("Check airflow & defrost cycles — icing risk detected.")
    if combined_stability < 70:
        recommendations.append("Environmental control weak — verify cooling & sealing.")
    if not recommendations:
        recommendations.append("Temperature and humidity conditions appear stable and healthy.")

    return {
        "meta": {
            "start": start_time.isoformat(),
            "end": end_time.isoformat(),
            "total_readings": n,
            "duration_hours": duration_hours,
            "sampling_interval_min": sampling_interval_min,
        },
        "kpis": {
            "avg_temperature": avg_temp,
            "avg_humidity": avg_hum,
            "stability_temp": temp_stability,
            "stability_humidity": hum_stability,
            "combined_stability": combined_stability,
            "condensation_risk_pct": condensation_risk_pct,
            "fogging_risk_pct": fogging_pct,
            "icing_risk_pct": icing_pct,
            "correlation_temp_humidity": correlation,
            "cooling_efficiency_score": cooling_efficiency,
            "trip_health_score": trip_health,
        },
        "events": {
            "micro_climate_pockets": micro_pockets,
        },
        "graphs": graph_data,
        "ai_insights": {
            "narrative": narrative,
            "recommendations": recommendations,
        },
    }
