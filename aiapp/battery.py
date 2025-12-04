import numpy as np
import pandas as pd

# ---------------------------------
# Tunable thresholds / constants
# ---------------------------------

# Voltage thresholds (adjust per device)
FULL_VOLTAGE = 4.20       # nominal full
CUTOFF_VOLTAGE = 3.50     # below this device dies
LOW_BATTERY_VOLTAGE = 3.70
CRITICAL_VOLTAGE = 3.60

SUDDEN_DROP_DELTA_V = 0.08   # sudden drop if voltage falls > 80 mV between samples


def _detect_battery_columns(df: pd.DataFrame):
    """
    Try to detect battery voltage and percentage columns from common names.
    Returns (voltage_col, percent_col) – any can be None.
    """
    cols_lower = {c.lower(): c for c in df.columns}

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
        "battery%",
        "batt_percent",
        "battery_level",
    ]

    voltage_col = None
    percent_col = None

    for key in voltage_candidates:
        if key in cols_lower:
            voltage_col = cols_lower[key]
            break

    for key in percent_candidates:
        if key in cols_lower:
            percent_col = cols_lower[key]
            break

    return voltage_col, percent_col


def compute_battery_analytics(df: pd.DataFrame) -> dict:
    """
    Battery analytics engine.

    Expects at minimum:
      - Timestamp
      - A battery column: either voltage or percentage (voltage preferred).

    Returns:
      - meta
      - kpis
      - events
      - graphs
      - battery_health_score
      - ai_insights (narrative + recommendations)
    """

    if "Timestamp" not in df.columns:
        return {
            "error": "Missing 'Timestamp' column in data."
        }

    df = df.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.sort_values("Timestamp").reset_index(drop=True)

    voltage_col, percent_col = _detect_battery_columns(df)

    if voltage_col is None and percent_col is None:
        return {
            "error": "No battery column detected. Expected one of common voltage or percentage names.",
            "expected_examples": [
                "BatteryVoltage", "battery_voltage", "Voltage", "Battery",
                "BatteryPercentage", "battery_percent", "battery_level"
            ],
            "actual_columns": list(df.columns),
        }

    # Build a single numeric series "battery_metric" we analyse.
    # Prefer real voltage if present.
    if voltage_col is not None:
        df["BatteryVoltage"] = df[voltage_col].astype(float)
        battery = df["BatteryVoltage"].to_numpy()
        is_voltage = True
    else:
        # Fallback to percentage – treat as 0..100 scale.
        df["BatteryPercent"] = df[percent_col].astype(float)
        battery = df["BatteryPercent"].to_numpy()
        is_voltage = False

    ts = df["Timestamp"]
    n = len(battery)
    if n == 0:
        return {"error": "No battery samples available."}

    # ---------- Sampling interval ----------
    deltas_sec = ts.diff().dt.total_seconds().dropna()
    if len(deltas_sec) > 0:
        sampling_interval_sec = float(deltas_sec[deltas_sec > 0].median())
    else:
        sampling_interval_sec = None
    sampling_interval_min = sampling_interval_sec / 60.0 if sampling_interval_sec else None
    sampling_interval_hours = sampling_interval_sec / 3600.0 if sampling_interval_sec else None

    start_time = ts.iloc[0]
    end_time = ts.iloc[-1]
    duration_hours = (end_time - start_time).total_seconds() / 3600.0

    first_val = float(battery[0])
    last_val = float(battery[-1])

    # ---------- Basic stats ----------
    avg_batt = float(np.mean(battery))
    min_batt = float(np.min(battery))
    max_batt = float(np.max(battery))
    range_batt = float(max_batt - min_batt)
    std_batt = float(np.std(battery, ddof=0))

    # ---------- Drain rate ----------
    if duration_hours > 0 and first_val > last_val:
        drain_rate_per_hour = (first_val - last_val) / duration_hours
    else:
        drain_rate_per_hour = 0.0

    # ---------- Remaining life estimate ----------
    estimated_hours_remaining = None
    estimated_shutdown_time = None

    if is_voltage and drain_rate_per_hour > 0 and last_val > CUTOFF_VOLTAGE:
        estimated_hours_remaining = (last_val - CUTOFF_VOLTAGE) / drain_rate_per_hour
        estimated_shutdown_time = end_time + pd.to_timedelta(estimated_hours_remaining, unit="h")
    elif (not is_voltage) and drain_rate_per_hour > 0 and last_val > 0:
        # percentage-based rough prediction
        estimated_hours_remaining = last_val / drain_rate_per_hour
        estimated_shutdown_time = end_time + pd.to_timedelta(estimated_hours_remaining, unit="h")

    # ---------- Low/Critical battery exposure ----------
    if is_voltage:
        low_mask = battery < LOW_BATTERY_VOLTAGE
        crit_mask = battery < CRITICAL_VOLTAGE
    else:
        # interpret percentage rules instead
        low_mask = battery < 30.0
        crit_mask = battery < 20.0

    low_points = int(low_mask.sum())
    crit_points = int(crit_mask.sum())

    low_pct = float(low_points / n * 100.0) if n else 0.0
    crit_pct = float(crit_points / n * 100.0) if n else 0.0

    if sampling_interval_min:
        low_duration_min = low_points * sampling_interval_min
        crit_duration_min = crit_points * sampling_interval_min
    else:
        low_duration_min = crit_duration_min = None

    # ---------- Sudden drops ----------
    sudden_drop_events = []
    if n > 1:
        diffs = np.diff(battery)
        for i, dv in enumerate(diffs):
            if dv <= -SUDDEN_DROP_DELTA_V:
                sudden_drop_events.append({
                    "time": ts.iloc[i + 1].isoformat(),
                    "delta": float(dv),
                    "before": float(battery[i]),
                    "after": float(battery[i + 1]),
                })

    # ---------- Charging events (segments of net increase) ----------
    charging_events = []
    if n > 1:
        diffs = np.diff(battery)
        in_charge = False
        charge_start_idx = None
        for i, dv in enumerate(diffs):
            if dv > 0 and not in_charge:
                in_charge = True
                charge_start_idx = i
            elif dv <= 0 and in_charge:
                in_charge = False
                end_idx = i
                if end_idx > charge_start_idx:
                    charging_events.append({
                        "start_time": ts.iloc[charge_start_idx].isoformat(),
                        "end_time": ts.iloc[end_idx].isoformat(),
                        "start_value": float(battery[charge_start_idx]),
                        "end_value": float(battery[end_idx]),
                    })
        if in_charge:
            end_idx = n - 1
            charging_events.append({
                "start_time": ts.iloc[charge_start_idx].isoformat(),
                "end_time": ts.iloc[end_idx].isoformat(),
                "start_value": float(battery[charge_start_idx]),
                "end_value": float(battery[end_idx]),
            })

    # ---------- Stability & health score ----------
    if is_voltage:
        stability_index = float(100.0 - std_batt * 100.0)
    else:
        stability_index = float(100.0 - std_batt * 1.0)  # percentage usually 0–100

    stability_index = max(0.0, min(100.0, stability_index))

    # Health scoring (rule-based)
    health = 100.0
    # High drain = penalty
    health -= min(drain_rate_per_hour * 50.0, 30.0) if drain_rate_per_hour > 0 else 0.0
    # Instability penalty
    health -= max(0.0, 100.0 - stability_index) * 0.3
    # Low/critical exposure penalty
    health -= low_pct * 0.2
    health -= crit_pct * 0.5
    # Sudden drops penalty
    health -= min(len(sudden_drop_events) * 2.0, 25.0)

    battery_health_score = float(max(0.0, min(100.0, health)))

    # ---------- Graph data ----------
    window = 5
    if n >= window:
        moving_avg = (
            pd.Series(battery)
            .rolling(window=window, min_periods=1)
            .mean()
            .astype(float)
            .tolist()
        )
    else:
        moving_avg = battery.tolist()

    graphs = {
        "battery_time_series": {
            "timestamps": [t.isoformat() for t in ts],
            "values": battery.astype(float).tolist(),
            "is_voltage": is_voltage,
            "units": "V" if is_voltage else "%",
        },
        "moving_average": {
            "window_points": window,
            "values": moving_avg,
        },
        "histogram": {
            "bins": np.histogram(battery, bins=20)[1].astype(float).tolist(),
            "counts": np.histogram(battery, bins=20)[0].astype(int).tolist(),
        },
    }

    # ---------- AI-style narrative ----------
    narrative = []

    unit_label = "V" if is_voltage else "%"
    narrative.append(
        f"Battery started at {first_val:.2f}{unit_label} and ended at {last_val:.2f}{unit_label} "
        f"over {duration_hours:.2f} hours."
    )
    narrative.append(
        f"Average battery level was {avg_batt:.2f}{unit_label} "
        f"(min {min_batt:.2f}{unit_label}, max {max_batt:.2f}{unit_label})."
    )
    narrative.append(
        f"Battery stability index is {stability_index:.1f}/100."
    )

    if drain_rate_per_hour > 0:
        narrative.append(
            f"Estimated drain rate is {drain_rate_per_hour:.4f}{unit_label} per hour."
        )
    else:
        narrative.append("Battery drain rate could not be reliably estimated (flat or increasing trend).")

    if low_pct > 0:
        narrative.append(
            f"Battery was in low state for {low_pct:.1f}% of samples."
        )
    if crit_pct > 0:
        narrative.append(
            f"Battery was in critical state for {crit_pct:.1f}% of samples."
        )

    if sudden_drop_events:
        narrative.append(
            f"{len(sudden_drop_events)} sudden drop events detected, "
            "indicating bursts of high current draw or possible power instability."
        )

    if charging_events:
        narrative.append(
            f"{len(charging_events)} charging segments detected; device appears to be recharged during the trip."
        )

    if estimated_hours_remaining is not None and estimated_shutdown_time is not None:
        narrative.append(
            f"Estimated remaining battery life is {estimated_hours_remaining:.1f} hours "
            f"(approx shutdown around {estimated_shutdown_time.isoformat()})."
        )

    narrative.append(
        f"Overall battery health score: {battery_health_score:.1f}/100."
    )

    # ---------- Recommendations ----------
    recommendations = []

    if drain_rate_per_hour > 0 and estimated_hours_remaining is not None and estimated_hours_remaining < 12:
        recommendations.append(
            "Battery is draining quickly; consider reducing reporting frequency or enabling power-save mode."
        )

    if low_pct > 10.0:
        recommendations.append(
            "Device spent significant time in low battery state; review charging cycles or replace the battery."
        )

    if crit_pct > 0:
        recommendations.append(
            "Critical battery levels detected; there is a risk of data loss or sudden shutdown."
        )

    if len(sudden_drop_events) > 0:
        recommendations.append(
            "Frequent sudden voltage drops suggest unstable power draw; review radio/sensor duty cycles."
        )

    if battery_health_score < 60.0:
        recommendations.append(
            "Battery health is degraded; consider proactive replacement or configuration changes."
        )

    if not recommendations:
        recommendations.append(
            "Battery behaviour appears healthy; current configuration can be maintained."
        )

    return {
        "meta": {
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "duration_hours": duration_hours,
            "total_readings": n,
            "sampling_interval_min": sampling_interval_min,
            "analyzed_as_voltage": is_voltage,
        },
        "kpis": {
            "first_value": first_val,
            "last_value": last_val,
            "avg_value": avg_batt,
            "min_value": min_batt,
            "max_value": max_batt,
            "range_value": range_batt,
            "std_dev": std_batt,
            "drain_rate_per_hour": drain_rate_per_hour,
            "stability_index": stability_index,
            "low_state_pct": low_pct,
            "critical_state_pct": crit_pct,
            "low_duration_min": low_duration_min,
            "critical_duration_min": crit_duration_min,
            "estimated_hours_remaining": estimated_hours_remaining,
            "battery_health_score": battery_health_score,
        },
        "events": {
            "sudden_drop_events": sudden_drop_events,
            "charging_events": charging_events,
        },
        "graphs": graphs,
        "ai_insights": {
            "narrative": narrative,
            "recommendations": recommendations,
        },
    }
