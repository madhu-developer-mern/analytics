import numpy as np
import pandas as pd

# Default humidity thresholds (tune for your domain)
MIN_HUMIDITY = 30.0   # too dry
MAX_HUMIDITY = 70.0   # too humid
SPIKE_DELTA = 5.0     # %RH jump to call it a spike


def compute_humidity_analytics(
    df: pd.DataFrame,
    min_h: float = MIN_HUMIDITY,
    max_h: float = MAX_HUMIDITY,
    spike_delta: float = SPIKE_DELTA,
) -> dict:
    """
    Humidity-only insights using Timestamp + Humidity columns.
    No temperature used here.
    """

    df = df.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.sort_values("Timestamp").reset_index(drop=True)
    df["Humidity"] = df["Humidity"].astype(float)

    ts = df["Timestamp"]
    hum = df["Humidity"].to_numpy()
    n = len(hum)

    if n == 0:
        return {"error": "No humidity data"}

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

    avg_h = float(np.mean(hum))
    min_h_val = float(np.min(hum))
    max_h_val = float(np.max(hum))
    hum_range = float(max_h_val - min_h_val)
    std_h = float(np.std(hum, ddof=0))

    # 1) Humidity Stability Index (lower std dev = better)
    stability_index = float(100 - std_h * 5)

    # 2) Excursions (too dry / too humid)
    high_mask = hum > max_h
    low_mask = hum < min_h
    high_count = int(high_mask.sum())
    low_count = int(low_mask.sum())

    total_points = n
    safe_mask = (~high_mask) & (~low_mask)
    safe_count = int(safe_mask.sum())

    if sampling_interval_min:
        duration_high_min = high_count * sampling_interval_min
        duration_low_min = low_count * sampling_interval_min
        duration_safe_min = safe_count * sampling_interval_min
    else:
        duration_high_min = duration_low_min = duration_safe_min = None

    # 3) Spikes (rapid humidity changes)
    if n > 1:
        diffs = np.diff(hum)
        spike_indices = np.where(np.abs(diffs) >= spike_delta)[0]
        spike_events = [
            {
                "time": ts.iloc[idx + 1].isoformat(),
                "delta_rh": float(diffs[idx]),
            }
            for idx in spike_indices
        ]
    else:
        spike_events = []

    # 4) Trend (linear regression RH vs time index)
    if n > 1:
        x = np.arange(n)
        slope, intercept = np.polyfit(x, hum, 1)
        trend = "RISING" if slope > 0.1 else ("FALLING" if slope < -0.1 else "FLAT")
        y_trend = (slope * x + intercept).astype(float).tolist()
    else:
        slope = 0.0
        intercept = hum[0]
        trend = "UNKNOWN"
        y_trend = hum.tolist()

    # 5) Excursion segments (continuous too-dry / too-humid zones)
    excursion_segments = []
    current_type = None
    current_start = None
    for i in range(n):
        is_high = high_mask[i]
        is_low = low_mask[i]
        this_type = "high" if is_high else ("low" if is_low else None)

        if this_type != current_type:
            if current_type is not None and current_start is not None:
                excursion_segments.append(
                    {
                        "type": current_type,
                        "start": ts.iloc[current_start].isoformat(),
                        "end": ts.iloc[i - 1].isoformat(),
                    }
                )
            if this_type is not None:
                current_start = i
            else:
                current_start = None
            current_type = this_type

    if current_type is not None and current_start is not None:
        excursion_segments.append(
            {
                "type": current_type,
                "start": ts.iloc[current_start].isoformat(),
                "end": ts.iloc[n - 1].isoformat(),
            }
        )

    # 6) Risk indices (simple rule-based)
    # mold risk: humidity > 70%
    mold_mask = hum > 70.0
    mold_pct = float(mold_mask.sum() / total_points * 100.0)

    # dryness risk: humidity < 40%
    dry_mask = hum < 40.0
    dry_pct = float(dry_mask.sum() / total_points * 100.0)

    # profile percentages
    safe_pct = (safe_count / total_points) * 100.0 if total_points else 0.0
    high_pct = (high_count / total_points) * 100.0 if total_points else 0.0
    low_pct = (low_count / total_points) * 100.0 if total_points else 0.0

    # Histogram for UI
    hist_counts, hist_edges = np.histogram(hum, bins=20)
    hist_counts = hist_counts.astype(int).tolist()
    hist_edges = hist_edges.astype(float).tolist()

    # Running average
    window = 5
    if n >= window:
        rolling = (
            pd.Series(hum)
            .rolling(window=window, min_periods=1)
            .mean()
            .astype(float)
            .tolist()
        )
    else:
        rolling = hum.tolist()

    # AI-style narrative
    narrative = []
    narrative.append(f"Humidity stability index is {stability_index:.1f}/100.")

    if high_count == 0 and low_count == 0:
        narrative.append("No humidity excursions detected; environment is well controlled.")
    else:
        narrative.append(
            f"Detected {high_count} high-humidity and {low_count} low-humidity excursions."
        )

    if mold_pct > 0:
        narrative.append(
            f"Humidity was above 70% for {mold_pct:.1f}% of the time – mold growth risk is elevated."
        )
    if dry_pct > 0:
        narrative.append(
            f"Humidity was below 40% for {dry_pct:.1f}% of the time – dehydration / dryness risk is elevated."
        )

    if trend == "RISING":
        narrative.append("Humidity trend is rising – possible moisture ingress or poor sealing.")
    elif trend == "FALLING":
        narrative.append("Humidity trend is falling – environment is drying.")
    else:
        narrative.append("Humidity is relatively stable over time.")

    if spike_events:
        narrative.append(
            f"{len(spike_events)} humidity spikes detected – likely door openings or sudden environment changes."
        )

    # Recommendations
    recommendations = []
    if mold_pct > 0:
        recommendations.append(
            "Improve dehumidification or storage practices to reduce high humidity periods."
        )
    if dry_pct > 0:
        recommendations.append(
            "For sensitive products, improve humidification or packaging to avoid drying out."
        )
    if trend == "RISING":
        recommendations.append(
            "Inspect doors, seals, and insulation for possible moisture ingress."
        )
    if not recommendations:
        recommendations.append("Humidity conditions are acceptable; maintain current controls.")

    result = {
        "meta": {
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "duration_hours": duration_hours,
            "total_readings": n,
            "sampling_interval_min": sampling_interval_min,
            "min_humidity_threshold": float(min_h),
            "max_humidity_threshold": float(max_h),
        },
        "kpis": {
            "avg_humidity": avg_h,
            "min_humidity": min_h_val,
            "max_humidity": max_h_val,
            "humidity_range": hum_range,
            "std_dev_humidity": std_h,
            "stability_index": stability_index,
            "high_excursion_count": high_count,
            "low_excursion_count": low_count,
            "mold_risk_pct": mold_pct,
            "dryness_risk_pct": dry_pct,
            "safe_zone_pct": safe_pct,
            "high_zone_pct": high_pct,
            "low_zone_pct": low_pct,
            "duration_high_min": duration_high_min,
            "duration_low_min": duration_low_min,
            "duration_safe_min": duration_safe_min,
        },
        "events": {
            "spike_events": spike_events,
            "excursion_segments": excursion_segments,
        },
        "graphs": {
            "humidity_time_series": {
                "timestamps": [t.isoformat() for t in ts],
                "humidity": hum.astype(float).tolist(),
                "thresholds": {
                    "min_rh": float(min_h),
                    "max_rh": float(max_h),
                },
            },
            "trend_line": {
                "slope_rh_per_point": float(slope),
                "intercept_rh": float(intercept),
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
                "min": float(np.min(hum)),
                "q1": float(np.percentile(hum, 25)),
                "median": float(np.median(hum)),
                "q3": float(np.percentile(hum, 75)),
                "max": float(np.max(hum)),
            },
            "zone_profile": {
                "labels": ["safe", "high", "low"],
                "percentages": [safe_pct, high_pct, low_pct],
            },
        },
        "ai_insights": {
            "narrative": narrative,
            "recommendations": recommendations,
        },
    }

    return result
