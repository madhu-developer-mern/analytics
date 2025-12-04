import numpy as np
import pandas as pd


# ---------------------------------------------
# AI constants
# ---------------------------------------------
FULL_VOLTAGE = 4.20
CUTOFF_VOLTAGE = 3.50
LOW_VOLTAGE = 3.70
CRITICAL_VOLTAGE = 3.60

TYPICAL_DRAIN_V_PER_HOUR = 0.02  # Reference drain for efficiency scoring


# ---------------------------------------------
# Battery column auto-detection
# ---------------------------------------------
def _detect_battery_column(df: pd.DataFrame):
    """Detect battery voltage or battery percentage column, including plain 'Battery'."""
    lower = {c.lower(): c for c in df.columns}

    voltage_candidates = [
        "batteryvoltage",
        "battery_voltage",
        "voltage",
        "battery_v",
        "batt_v",
    ]
    percent_candidates = [
        "batterypercentage",
        "battery_percent",
        "battery_level",
        "battery%",
        "battery",        # ← Your file contains "Battery" so treat it as % column
    ]

    vcol = None
    pcol = None

    for name in voltage_candidates:
        if name in lower:
            vcol = lower[name]
            break

    for name in percent_candidates:
        if name in lower:
            pcol = lower[name]
            break

    # fallback: any column containing "battery"
    if vcol is None and pcol is None:
        for key, orig in lower.items():
            if "battery" in key:
                pcol = orig
                break

    return vcol, pcol


# ---------------------------------------------
# Main AI Insights Function
# ---------------------------------------------
def compute_battery_ai_layer(df: pd.DataFrame) -> dict:
    if "Timestamp" not in df.columns:
        return {"error": "Missing 'Timestamp' column"}

    df = df.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.sort_values("Timestamp").reset_index(drop=True)

    # -----------------------------------------
    # Detect battery column
    # -----------------------------------------
    vcol, pcol = _detect_battery_column(df)

    if vcol:
        # Voltage column → direct numeric
        series = df[vcol].astype(str).str.replace("%", "", regex=False).str.strip()
        df["Battery"] = pd.to_numeric(series, errors="coerce")
        is_voltage = True

    elif pcol:
        # Percentage column → strip % and convert
        series = df[pcol].astype(str).str.replace("%", "", regex=False).str.strip()
        df["Battery"] = pd.to_numeric(series, errors="coerce")
        is_voltage = False

    else:
        return {
            "error": "No battery column found",
            "actual_columns": list(df.columns),
        }

    # Remove invalid rows
    df = df[df["Battery"].notna()].reset_index(drop=True)
    if df.empty:
        return {"error": "All battery values were non-numeric"}

    ts = df["Timestamp"]
    batt = df["Battery"].to_numpy()
    n = len(batt)

    # -----------------------------------------
    # Sampling interval
    # -----------------------------------------
    deltas = ts.diff().dt.total_seconds().dropna()
    if len(deltas) > 0:
        sec = float(deltas.median())
    else:
        sec = None

    hr_int = sec / 3600.0 if sec else None
    start_time = ts.iloc[0]
    end_time = ts.iloc[-1]
    duration_hours = (end_time - start_time).total_seconds() / 3600.0

    # -----------------------------------------
    # Basic Stats
    # -----------------------------------------
    avg = float(np.mean(batt))
    std = float(np.std(batt))
    minv = float(np.min(batt))
    maxv = float(np.max(batt))
    first = float(batt[0])
    last = float(batt[-1])

    # -----------------------------------------
    # Drain Rate
    # -----------------------------------------
    if duration_hours > 0 and first > last:
        drain_rate = (first - last) / duration_hours
    else:
        drain_rate = 0.0

    # -----------------------------------------
    # Low & Critical Exposure
    # -----------------------------------------
    if is_voltage:
        low_mask = batt < LOW_VOLTAGE
        crit_mask = batt < CRITICAL_VOLTAGE
    else:  # percentage
        low_mask = batt < 30
        crit_mask = batt < 20

    low_pct = float(low_mask.sum() / n * 100)
    crit_pct = float(crit_mask.sum() / n * 100)

    # -----------------------------------------
    # Sudden drops
    # -----------------------------------------
    sudden_drop_count = 0
    if n > 1 and hr_int and hr_int > 0:
        diffs = np.diff(batt)
        sudden_drop_count = int((diffs <= -0.08).sum())
        slope_series = (diffs / hr_int).tolist()
    else:
        slope_series = []

    # -----------------------------------------
    # Battery Profile Classification
    # -----------------------------------------
    profile = "NORMAL"

    if duration_hours >= 6 and abs(drain_rate) < 0.005 and std < 0.01:
        profile = "IDLE"
    elif drain_rate > 0.03 or low_pct > 20 or crit_pct > 5:
        profile = "HIGH_LOAD"

    if sudden_drop_count > 5 or std > 0.05:
        profile = "DEGRADED"

    # -----------------------------------------
    # Correlations
    # -----------------------------------------
    corr_temp = None
    corr_speed = None

    if "Temperature" in df.columns:
        try:
            temp = df["Temperature"].astype(float).to_numpy()
            if np.std(temp) > 0:
                corr_temp = float(np.corrcoef(batt, temp)[0, 1])
        except:
            pass

    if "Speed" in df.columns:
        try:
            spd = df["Speed"].astype(float).to_numpy()
            if np.std(spd) > 0:
                corr_speed = float(np.corrcoef(batt, spd)[0, 1])
        except:
            pass

    # -----------------------------------------
    # Utilization Efficiency
    # -----------------------------------------
    utilization_efficiency = None
    if is_voltage and drain_rate > 0:
        theoretical_hours = (first - CUTOFF_VOLTAGE) / TYPICAL_DRAIN_V_PER_HOUR
        if theoretical_hours > 0:
            utilization_efficiency = min(100.0, (duration_hours / theoretical_hours) * 100.0)

    # -----------------------------------------
    # Remaining Useful Life Confidence
    # -----------------------------------------
    rul_confidence_score = None
    monotone_decreasing_ratio = None
    if n > 1:
        diffs = np.diff(batt)
        dec_steps = (diffs <= 0).sum()
        monotone_decreasing_ratio = dec_steps / (n - 1)
        rul_confidence_score = min(100.0, 50 + monotone_decreasing_ratio * 50)

    # -----------------------------------------
    # Anomaly Score
    # -----------------------------------------
    anomaly_score = 0.0
    if drain_rate > TYPICAL_DRAIN_V_PER_HOUR * 2:
        anomaly_score += 30
    if std > 0.05:
        anomaly_score += 25
    if sudden_drop_count > 5:
        anomaly_score += 20
    if crit_pct > 10:
        anomaly_score += 25

    anomaly_score = min(100.0, anomaly_score)
    anomaly_flag = anomaly_score >= 50

    # -----------------------------------------
    # AI Narrative
    # -----------------------------------------
    unit = "V" if is_voltage else "%"

    narrative = [
        f"Battery profile classified as {profile}.",
        f"Average battery level {avg:.2f}{unit} (min {minv:.2f}{unit}, max {maxv:.2f}{unit}).",
        f"Battery standard deviation {std:.4f}{unit}.",
    ]

    if drain_rate > 0:
        narrative.append(f"Drain rate {drain_rate:.4f}{unit}/hr over {duration_hours:.1f} hrs.")

    if corr_temp is not None:
        narrative.append(f"Correlation with temperature: {corr_temp:.3f}")

    if corr_speed is not None:
        narrative.append(f"Correlation with speed: {corr_speed:.3f}")

    if anomaly_flag:
        narrative.append(f"Anomaly detected (score {anomaly_score:.1f}/100).")

    # -----------------------------------------
    # Recommendations
    # -----------------------------------------
    recommendations = []

    if profile == "DEGRADED":
        recommendations.append("Battery appears degraded; replacement recommended.")

    if profile == "HIGH_LOAD":
        recommendations.append("High load detected; reduce reporting/transmission frequency.")

    if corr_temp and corr_temp > 0.5:
        recommendations.append("High temperature accelerates discharge; reduce thermal exposure.")

    if anomaly_flag:
        recommendations.append("Abnormal discharge detected; inspect sensor and radio activity.")

    if not recommendations:
        recommendations.append("Battery performance normal.")

    # -----------------------------------------
    # Build JSON Response
    # -----------------------------------------
    return {
        "meta": {
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "duration_hours": duration_hours,
            "total_readings": n,
            "interpreted_as_voltage": is_voltage,
        },
        "profile": {
            "battery_profile": profile,
            "drain_rate_per_hour": drain_rate,
            "std_dev": std,
            "low_pct": low_pct,
            "critical_pct": crit_pct,
            "sudden_drop_count": sudden_drop_count,
        },
        "correlations": {
            "battery_vs_temperature": corr_temp,
            "battery_vs_speed": corr_speed,
        },
        "efficiency": {
            "utilization_efficiency_score": utilization_efficiency,
        },
        "rul": {
            "monotone_decreasing_ratio": monotone_decreasing_ratio,
            "rul_confidence_score": rul_confidence_score,
        },
        "anomaly": {
            "anomaly_score": anomaly_score,
            "anomaly_flag": anomaly_flag,
        },
        "graphs": {
            "battery_slope_series": {
                "timestamps": [t.isoformat() for t in ts[1:]],
                "slope_per_hour": slope_series,
            }
        },
        "ai_summary": {
            "narrative": narrative,
            "recommendations": recommendations,
        },
    }
