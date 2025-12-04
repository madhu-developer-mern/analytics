import os
import json
import numpy as np
import pandas as pd
from django.http import JsonResponse
from django.views.decorators.http import require_http_methods
from django.views.decorators.csrf import csrf_exempt
from .humidity import compute_humidity_analytics
from .humvstemp import compute_temp_humidity_analytics
from .triphealth import compute_trip_health
from .route import compute_route_health
from .battery import compute_battery_analytics
from .ai import compute_battery_ai_layer

# -------------------------------------------------------------------
# CONFIG
# -------------------------------------------------------------------

EXCEL_FILE_PATH = r"C:\Users\Madhu B\Downloads\Iot_analytics\TF60000040_2025-12-02.xlsx"

TEMP_MIN_THRESHOLD = 2.0   # adjust to your business
TEMP_MAX_THRESHOLD = 8.0   # adjust to your business
SHOCK_DELTA_C = 2.0        # temperature jump to call it a "shock"


# -------------------------------------------------------------------
# DATA LOADER
# -------------------------------------------------------------------

def _load_temperature_df():
    if not os.path.exists(EXCEL_FILE_PATH):
        raise FileNotFoundError(f"File not found: {EXCEL_FILE_PATH}")

    df = pd.read_excel(EXCEL_FILE_PATH)

    required_cols = {"Timestamp", "Temperature"}
    if not required_cols.issubset(df.columns):
        raise ValueError(
            f"Excel file missing required columns: {required_cols}, actual: {set(df.columns)}"
        )

    df = df.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.sort_values("Timestamp").reset_index(drop=True)
    df["Temperature"] = df["Temperature"].astype(float)
    return df


# -------------------------------------------------------------------
# CORE ANALYTICS
# -------------------------------------------------------------------

def _compute_full_temperature_analytics(
    df: pd.DataFrame,
    min_th: float = TEMP_MIN_THRESHOLD,
    max_th: float = TEMP_MAX_THRESHOLD,
    shock_delta: float = SHOCK_DELTA_C,
):
    ts = df["Timestamp"]
    temps = df["Temperature"].to_numpy()
    n = len(temps)

    if n == 0:
        return {"error": "No data"}

    # --- Basic stats ---
    start_time = ts.iloc[0]
    end_time = ts.iloc[-1]
    duration_hours = (end_time - start_time).total_seconds() / 3600.0

    deltas_sec = ts.diff().dt.total_seconds().dropna()
    if len(deltas_sec) > 0:
        sampling_interval_sec = float(deltas_sec[deltas_sec > 0].median())
    else:
        sampling_interval_sec = None
    sampling_interval_min = sampling_interval_sec / 60.0 if sampling_interval_sec else None

    avg_temp = float(np.mean(temps))
    min_temp = float(np.min(temps))
    max_temp = float(np.max(temps))
    temp_range = float(max_temp - min_temp)
    std_dev = float(np.std(temps, ddof=0))

    # Stability index
    stability_index = float(100 - std_dev * 10)

    # Excursions
    high_mask = temps > max_th
    low_mask = temps < min_th
    high_count = int(high_mask.sum())
    low_count = int(low_mask.sum())

    # Time-in-zone profile
    total_points = n
    safe_mask = (~high_mask) & (~low_mask)
    safe_count = int(safe_mask.sum())
    warn_mask = (temps >= max_th) & (temps < max_th + 2)  # example warning band
    warn_count = int(warn_mask.sum())
    danger_count = high_count  # simple mapping; refine later if needed

    if sampling_interval_min:
        duration_high_min = high_count * sampling_interval_min
        duration_low_min = low_count * sampling_interval_min
        duration_safe_min = safe_count * sampling_interval_min
    else:
        duration_high_min = duration_low_min = duration_safe_min = None

    # Shock events (big jumps)
    if n > 1:
        diffs = np.diff(temps)
        shock_indices = np.where(np.abs(diffs) >= shock_delta)[0]
        shock_events = [
            {
                "time": ts.iloc[idx + 1].isoformat(),
                "delta_c": float(diffs[idx]),
            }
            for idx in shock_indices
        ]
    else:
        shock_events = []

    # Linear regression for trend
    if n > 1:
        x = np.arange(n)
        slope, intercept = np.polyfit(x, temps, 1)
        trend = "RISING" if slope > 0.1 else ("FALLING" if slope < -0.1 else "FLAT")
        y_trend = (slope * x + intercept).astype(float).tolist()
    else:
        slope = 0.0
        intercept = temps[0]
        trend = "UNKNOWN"
        y_trend = temps.tolist()

    # Excursion segments
    excursion_segments = []
    current_type = None
    current_start = None
    for i in range(n):
        is_high = high_mask[i]
        is_low = low_mask[i]
        this_type = "high" if is_high else ("low" if is_low else None)

        if this_type != current_type:
            if current_type is not None and current_start is not None:
                excursion_segments.append({
                    "type": current_type,
                    "start": ts.iloc[current_start].isoformat(),
                    "end": ts.iloc[i - 1].isoformat(),
                })
            if this_type is not None:
                current_start = i
            else:
                current_start = None
            current_type = this_type

    if current_type is not None and current_start is not None:
        excursion_segments.append({
            "type": current_type,
            "start": ts.iloc[current_start].isoformat(),
            "end": ts.iloc[n - 1].isoformat(),
        })

    # Recovery times (for each high excursion)
    recovery_events = []
    for seg in excursion_segments:
        if seg["type"] != "high":
            continue
        start_idx = ts[ts == pd.to_datetime(seg["start"])].index[0]
        end_idx = ts[ts == pd.to_datetime(seg["end"])].index[0]
        recovered_idx = None
        for j in range(end_idx + 1, n):
            if temps[j] <= max_th:
                recovered_idx = j
                break
        if recovered_idx is not None:
            rec_time = (ts.iloc[recovered_idx] - ts.iloc[start_idx]).total_seconds() / 60.0
            recovery_events.append({
                "excursion_start": seg["start"],
                "recovered_at": ts.iloc[recovered_idx].isoformat(),
                "recovery_min": rec_time,
            })

    avg_recovery_min = float(np.mean([e["recovery_min"] for e in recovery_events])) if recovery_events else None

    # Simple probabilities
    excursion_intervals = high_count + low_count
    excursion_probability = float(excursion_intervals / total_points) if total_points else 0.0

    # Cooling health score
    cooling_health_score = 100.0
    cooling_health_score -= excursion_probability * 50.0
    cooling_health_score -= max(0.0, slope) * 5.0
    if avg_recovery_min and avg_recovery_min > 0:
        cooling_health_score -= min(avg_recovery_min / 10.0, 20.0)
    cooling_health_score = float(max(0.0, min(100.0, cooling_health_score)))

    # Sensor fault heuristics
    sensor_flags = []
    if temp_range < 0.3:
        sensor_flags.append("Temperature almost flat – possible stuck sensor or no variation.")
    if std_dev > 10:
        sensor_flags.append("Very high noise – possible bad sensor or environment.")
    if len(shock_events) > 10:
        sensor_flags.append("Frequent shock events – verify sensor mounting & environment.")

    # Profile percentages
    safe_pct = (safe_count / total_points) * 100.0 if total_points else 0.0
    warn_pct = (warn_count / total_points) * 100.0 if total_points else 0.0
    danger_pct = (danger_count / total_points) * 100.0 if total_points else 0.0

    # Histogram data
    hist_counts, hist_edges = np.histogram(temps, bins=20)
    hist_counts = hist_counts.astype(int).tolist()
    hist_edges = hist_edges.astype(float).tolist()

    # Running average (for graph smoothing)
    window = 5
    if n >= window:
        rolling = pd.Series(temps).rolling(window=window, min_periods=1).mean().astype(float).tolist()
    else:
        rolling = temps.tolist()

    # AI-style narrative
    narrative = []

    narrative.append(f"Overall temperature stability index is {stability_index:.1f}/100.")
    if excursion_intervals == 0:
        narrative.append("No temperature excursions detected. Trip is fully compliant.")
    else:
        narrative.append(
            f"{excursion_intervals} excursions detected "
            f"({high_count} high, {low_count} low) over the trip."
        )

    if trend == "RISING":
        narrative.append("Temperature trend is rising – possible cooling performance issue.")
    elif trend == "FALLING":
        narrative.append("Temperature trend is falling – cooling is improving.")
    else:
        narrative.append("Temperature trend is stable on average.")

    if avg_recovery_min:
        narrative.append(f"Average recovery time after high excursions is {avg_recovery_min:.1f} minutes.")

    if sensor_flags:
        narrative.extend(sensor_flags)

    if safe_pct < 90:
        narrative.append(
            f"Product stayed in safe zone only {safe_pct:.1f}% of the time. "
            "Consider improving insulation, door discipline, or equipment maintenance."
        )

    recommendations = []
    if excursion_intervals > 0:
        recommendations.append("Review loading/unloading and door-open procedures around excursion times.")
    if trend == "RISING":
        recommendations.append("Inspect refrigeration unit and verify set points and airflow.")
    if cooling_health_score < 70:
        recommendations.append("Schedule preventive maintenance for this asset.")
    if not recommendations:
        recommendations.append("System behaved well. Maintain current operating practices.")

    result = {
        "meta": {
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "duration_hours": duration_hours,
            "total_readings": n,
            "sampling_interval_min": sampling_interval_min,
            "min_threshold_c": float(min_th),
            "max_threshold_c": float(max_th),
        },
        "kpis": {
            "avg_temperature_c": avg_temp,
            "min_temperature_c": min_temp,
            "max_temperature_c": max_temp,
            "temperature_range_c": temp_range,
            "std_dev_c": std_dev,
            "stability_index": stability_index,
            "high_excursion_count": high_count,
            "low_excursion_count": low_count,
            "safe_zone_pct": safe_pct,
            "warning_zone_pct": warn_pct,
            "danger_zone_pct": danger_pct,
            "excursion_probability": excursion_probability,
            "average_recovery_min": avg_recovery_min,
            "cooling_health_score": cooling_health_score,
        },
        "events": {
            "shock_events": shock_events,
            "excursion_segments": excursion_segments,
            "recovery_events": recovery_events,
        },
        "graphs": {
            "temperature_time_series": {
                "timestamps": [t.isoformat() for t in ts],
                "temperatures": temps.astype(float).tolist(),
                "thresholds": {
                    "min_c": float(min_th),
                    "max_c": float(max_th),
                },
            },
            "trend_line": {
                "slope_c_per_point": float(slope),
                "intercept_c": float(intercept),
                "trend_label": trend,
                "y_trend": y_trend,
            },
            "running_average": {
                "window_points": window,
                "values": rolling,
            },
            "histogram": {
                "bins": hist_edges,
                "counts": hist_counts,
            },
            "boxplot": {
                "min": float(np.min(temps)),
                "q1": float(np.percentile(temps, 25)),
                "median": float(np.median(temps)),
                "q3": float(np.percentile(temps, 75)),
                "max": float(np.max(temps)),
            },
            "zone_profile": {
                "labels": ["safe", "warning", "danger"],
                "percentages": [safe_pct, warn_pct, danger_pct],
            },
        },
        "ai_insights": {
            "narrative": narrative,
            "recommendations": recommendations,
        },
    }

    return result


# -------------------------------------------------------------------
# PUBLIC VIEW
# -------------------------------------------------------------------

@require_http_methods(["GET"])
def temperature_full_analytics_view(request):
    """
    GET /ai/temperature-analytics/
    """
    try:
        df = _load_temperature_df()
        analytics = _compute_full_temperature_analytics(df)
    except FileNotFoundError as e:
        return JsonResponse({"error": str(e)}, status=500)
    except ValueError as e:
        return JsonResponse({"error": str(e)}, status=400)
    except Exception as e:
        return JsonResponse(
            {"error": "Unexpected error computing analytics", "details": str(e)},
            status=500,
        )

    return JsonResponse(analytics, safe=False)


@require_http_methods(["GET"])
def humidity_analytics_view(request):
    """
    GET /ai/humidity-analytics/
    Reads the Excel file, computes humidity-only insights and returns JSON.
    """
    if not os.path.exists(EXCEL_FILE_PATH):
        return JsonResponse(
            {"error": f"File not found: {EXCEL_FILE_PATH}"},
            status=500,
        )

    try:
        df = pd.read_excel(EXCEL_FILE_PATH)
    except Exception as e:
        return JsonResponse(
            {"error": "Unable to read Excel file", "details": str(e)},
            status=500,
        )

    required_cols = {"Timestamp", "Humidity"}
    if not required_cols.issubset(df.columns):
        return JsonResponse(
            {
                "error": "Excel file missing required columns",
                "required_columns": list(required_cols),
                "actual_columns": list(df.columns),
            },
            status=400,
        )

    try:
        insights = compute_humidity_analytics(df)
    except Exception as e:
        return JsonResponse(
            {"error": "Failed to compute humidity analytics", "details": str(e)},
            status=500,
        )

    return JsonResponse(insights, safe=False)

@require_http_methods(["GET"])
def temp_humidity_analytics_view(request):
    """
    GET /ai/temp-humidity-analytics/
    Computes combined Temp + Humidity insights.
    """
    if not os.path.exists(EXCEL_FILE_PATH):
        return JsonResponse({"error": f"File missing: {EXCEL_FILE_PATH}"}, status=500)

    try:
        df = pd.read_excel(EXCEL_FILE_PATH)
    except Exception as e:
        return JsonResponse({"error": "Could not read Excel", "details": str(e)}, status=500)

    required_cols = {"Timestamp", "Temperature", "Humidity"}
    if not required_cols.issubset(df.columns):
        return JsonResponse(
            {
                "error": "Excel missing columns",
                "required": list(required_cols),
                "got": list(df.columns),
            },
            status=400,
        )

    try:
        analytics = compute_temp_humidity_analytics(df)
    except Exception as e:
        return JsonResponse({"error": "Analysis failed", "details": str(e)}, status=500)

    return JsonResponse(analytics, safe=False)


@require_http_methods(["GET"])
def trip_health_analytics_view(request):
    """
    GET /ai/trip-health-analytics/
    Unified Temp + Humidity Trip Health Score 100 engine.
    """
    if not os.path.exists(EXCEL_FILE_PATH):
        return JsonResponse(
            {"error": f"File not found: {EXCEL_FILE_PATH}"},
            status=500,
        )

    try:
        df = pd.read_excel(EXCEL_FILE_PATH)
    except Exception as e:
        return JsonResponse(
            {"error": "Unable to read Excel file", "details": str(e)},
            status=500,
        )

    required_cols = {"Timestamp", "Temperature", "Humidity"}
    if not required_cols.issubset(df.columns):
        return JsonResponse(
            {
                "error": "Excel file missing required columns",
                "required_columns": list(required_cols),
                "actual_columns": list(df.columns),
            },
            status=400,
        )

    try:
        result = compute_trip_health(df)
    except Exception as e:
        return JsonResponse(
            {"error": "Trip health computation failed", "details": str(e)},
            status=500,
        )

    return JsonResponse(result, safe=False)


@require_http_methods(["GET"])
def route_health_analytics_view(request):
    """
    GET /ai/route-health-analytics/
    Computes route health using lat/long (+ optional speed).
    """
    if not os.path.exists(EXCEL_FILE_PATH):
        return JsonResponse(
            {"error": f"File not found: {EXCEL_FILE_PATH}"},
            status=500,
        )

    try:
        df = pd.read_excel(EXCEL_FILE_PATH)
    except Exception as e:
        return JsonResponse(
            {"error": "Unable to read Excel file", "details": str(e)},
            status=500,
        )

    required_cols = {"Timestamp", "Latitude", "Longitude"}
    if not required_cols.issubset(df.columns):
        return JsonResponse(
            {
                "error": "Excel file missing required columns",
                "required_columns": list(required_cols),
                "actual_columns": list(df.columns),
            },
            status=400,
        )

    try:
        result = compute_route_health(df)
    except Exception as e:
        return JsonResponse(
            {"error": "Route health computation failed", "details": str(e)},
            status=500,
        )

    return JsonResponse(result, safe=False)


@require_http_methods(["GET"])
def battery_analytics_view(request):
    """
    GET /ai/battery-analytics/
    Computes battery-only analytics from the XLSX.
    """
    if not os.path.exists(EXCEL_FILE_PATH):
        return JsonResponse(
            {"error": f"File not found: {EXCEL_FILE_PATH}"},
            status=500,
        )

    try:
        df = pd.read_excel(EXCEL_FILE_PATH)
    except Exception as e:
        return JsonResponse(
            {"error": "Unable to read Excel file", "details": str(e)},
            status=500,
        )

    try:
        result = compute_battery_analytics(df)
    except Exception as e:
        return JsonResponse(
            {"error": "Battery analytics computation failed", "details": str(e)},
            status=500,
        )

    return JsonResponse(result, safe=False)

@require_http_methods(["GET"])
def battery_ai_insights_view(request):
    """
    GET /ai/battery-ai-insights/
    Advanced AI-style battery insights (profile, correlations, anomalies, efficiency, RUL).
    """
    if not os.path.exists(EXCEL_FILE_PATH):
        return JsonResponse(
            {"error": f"File not found: {EXCEL_FILE_PATH}"},
            status=500,
        )

    try:
        df = pd.read_excel(EXCEL_FILE_PATH)
    except Exception as e:
        return JsonResponse(
            {"error": "Unable to read Excel file", "details": str(e)},
            status=500,
        )

    try:
        result = compute_battery_ai_layer(df)
    except Exception as e:
        return JsonResponse(
            {"error": "AI insights computation failed", "details": str(e)},
            status=500,
        )

    return JsonResponse(result, safe=False)
