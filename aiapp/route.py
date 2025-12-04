import numpy as np
import pandas as pd
import math

# -------------------------------
# Tunable thresholds
# -------------------------------

SPEED_LIMIT_KMPH = 80.0        # generic speed limit (you can customize per route later)
IDLE_SPEED_KMPH = 3.0          # below this is considered idle/stop
MIN_STOP_MIN = 3.0             # minimum minutes to treat as a "stop"
HARSH_BRAKE_DELTA_KMPH = -15.0 # sudden drop in speed between samples
HARSH_ACCEL_DELTA_KMPH = 15.0  # sudden increase in speed


# -------------------------------
# Helpers
# -------------------------------

def haversine_km(lat1, lon1, lat2, lon2):
    """
    Haversine distance between two GPS points in kilometers.
    Inputs in degrees.
    """
    R = 6371.0  # Earth radius in km

    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return R * c


# -------------------------------
# Core Route Health Analytics
# -------------------------------

def compute_route_health(df: pd.DataFrame) -> dict:
    """
    Route health analytics from Timestamp + Latitude + Longitude (+ optional Speed).
    Expects columns:
      - 'Timestamp'
      - 'Latitude'
      - 'Longitude'
      - Optional: 'Speed' (in km/h). If absent, it will be computed.
    Returns:
      - meta
      - movement_metrics
      - driving_behaviour
      - stops
      - graphs
      - route_health_score
      - ai_insights (narrative + recommendations)
    """

    df = df.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.sort_values("Timestamp").reset_index(drop=True)
    df["Latitude"] = df["Latitude"].astype(float)
    df["Longitude"] = df["Longitude"].astype(float)

    ts = df["Timestamp"]
    lat = df["Latitude"].to_numpy()
    lon = df["Longitude"].to_numpy()
    n = len(df)

    if n == 0:
        return {"error": "No GPS data"}

    # ---------- Sampling interval ----------
    deltas_sec = ts.diff().dt.total_seconds().dropna()
    if len(deltas_sec) > 0:
        sampling_interval_sec = float(deltas_sec[deltas_sec > 0].median())
    else:
        sampling_interval_sec = None
    sampling_interval_min = sampling_interval_sec / 60.0 if sampling_interval_sec else None

    # ---------- Distance & speed ----------
    # distance between consecutive points
    if n > 1:
        segment_dist_km = haversine_km(lat[:-1], lon[:-1], lat[1:], lon[1:])
        total_distance_km = float(np.sum(segment_dist_km))
    else:
        segment_dist_km = np.array([])
        total_distance_km = 0.0

    # speed from data or compute if missing
    if "Speed" in df.columns:
        speed_kmph = df["Speed"].astype(float).to_numpy()
    else:
        if n > 1 and sampling_interval_sec and sampling_interval_sec > 0:
            # speed on segments
            seg_speed_kmph = (segment_dist_km * 1000.0) / sampling_interval_sec * 3.6
            speed_kmph = np.zeros(n)
            speed_kmph[0] = seg_speed_kmph[0] if len(seg_speed_kmph) > 0 else 0.0
            speed_kmph[1:] = seg_speed_kmph
        else:
            speed_kmph = np.zeros(n)

    # ---------- Time / duration ----------
    start_time = ts.iloc[0]
    end_time = ts.iloc[-1]
    duration_hours = (end_time - start_time).total_seconds() / 3600.0

    # ---------- Idle / moving ----------
    idle_mask = speed_kmph <= IDLE_SPEED_KMPH
    idle_points = int(idle_mask.sum())
    moving_points = n - idle_points

    if sampling_interval_min:
        idle_time_min = idle_points * sampling_interval_min
        moving_time_min = moving_points * sampling_interval_min
    else:
        idle_time_min = moving_time_min = None

    idle_ratio = float(idle_points / n) if n else 0.0

    # ---------- Stops (contiguous idle segments) ----------
    stops = []
    if n > 1 and sampling_interval_min:
        in_stop = False
        stop_start_idx = None
        for i in range(n):
            if idle_mask[i] and not in_stop:
                in_stop = True
                stop_start_idx = i
            elif not idle_mask[i] and in_stop:
                # stop ended at i-1
                in_stop = False
                stop_end_idx = i - 1
                duration_min = (stop_end_idx - stop_start_idx + 1) * sampling_interval_min
                if duration_min >= MIN_STOP_MIN:
                    stops.append({
                        "start_time": ts.iloc[stop_start_idx].isoformat(),
                        "end_time": ts.iloc[stop_end_idx].isoformat(),
                        "duration_min": duration_min,
                        "latitude": float(lat[stop_start_idx]),
                        "longitude": float(lon[stop_start_idx]),
                    })
        # if ended while still in stop
        if in_stop:
            stop_end_idx = n - 1
            duration_min = (stop_end_idx - stop_start_idx + 1) * sampling_interval_min
            if duration_min >= MIN_STOP_MIN:
                stops.append({
                    "start_time": ts.iloc[stop_start_idx].isoformat(),
                    "end_time": ts.iloc[stop_end_idx].isoformat(),
                    "duration_min": duration_min,
                    "latitude": float(lat[stop_start_idx]),
                    "longitude": float(lon[stop_start_idx]),
                })

    # ---------- Overspeed & harsh events ----------
    overspeed_mask = speed_kmph > SPEED_LIMIT_KMPH
    overspeed_points = int(overspeed_mask.sum())
    overspeed_pct = float(overspeed_points / n * 100.0) if n else 0.0

    harsh_brake_events = []
    harsh_accel_events = []
    if n > 1:
        speed_diff = np.diff(speed_kmph)  # km/h difference per sample

        for i, ds in enumerate(speed_diff):
            t = ts.iloc[i + 1].isoformat()
            if ds <= HARSH_BRAKE_DELTA_KMPH:
                harsh_brake_events.append({
                    "time": t,
                    "delta_speed_kmph": float(ds),
                })
            elif ds >= HARSH_ACCEL_DELTA_KMPH:
                harsh_accel_events.append({
                    "time": t,
                    "delta_speed_kmph": float(ds),
                })

    # ---------- Movement metrics ----------
    avg_speed_kmph = float(np.mean(speed_kmph)) if n > 0 else 0.0
    max_speed_kmph = float(np.max(speed_kmph)) if n > 0 else 0.0

    # ---------- Route Health Score (0–100) ----------
    score = 100.0

    # Idle penalty
    score -= idle_ratio * 20.0  # if idle 50% => -10 points

    # Overspeed penalty
    score -= overspeed_pct * 0.4  # 10% overspeed => -4 points

    # Harsh driving penalty
    score -= min(len(harsh_brake_events) * 1.5, 20.0)
    score -= min(len(harsh_accel_events) * 1.0, 15.0)

    # Many long stops -> penalty
    score -= min(len(stops) * 1.0, 15.0)

    route_health_score = float(max(0.0, min(100.0, score)))

    # ---------- Graph data ----------
    graphs = {
        "time_series": {
            "timestamps": [t.isoformat() for t in ts],
            "speed_kmph": speed_kmph.astype(float).tolist(),
            "idle_mask": idle_mask.astype(bool).tolist(),
            "overspeed_mask": overspeed_mask.astype(bool).tolist(),
        },
        "distance_profile": {
            "cumulative_distance_km": float(total_distance_km),
        },
    }

    # ---------- AI-style narrative ----------
    narrative = []

    narrative.append(
        f"Trip duration: {duration_hours:.2f} hours, distance travelled: {total_distance_km:.2f} km."
    )
    narrative.append(
        f"Average speed: {avg_speed_kmph:.1f} km/h, maximum speed: {max_speed_kmph:.1f} km/h."
    )

    if idle_time_min is not None:
        narrative.append(
            f"Idle time: {idle_time_min:.1f} minutes "
            f"({idle_ratio * 100.0:.1f}% of trip samples)."
        )

    if overspeed_points == 0:
        narrative.append("No overspeed events above the configured speed limit.")
    else:
        narrative.append(
            f"{overspeed_points} overspeed samples detected "
            f"({overspeed_pct:.1f}% of all samples)."
        )

    if harsh_brake_events:
        narrative.append(
            f"{len(harsh_brake_events)} harsh braking events detected, "
            "indicating aggressive deceleration."
        )

    if harsh_accel_events:
        narrative.append(
            f"{len(harsh_accel_events)} harsh acceleration events detected, "
            "indicating aggressive starts."
        )

    if stops:
        total_stops = len(stops)
        longest_stop = max(stops, key=lambda s: s["duration_min"])
        narrative.append(
            f"{total_stops} significant stops (≥ {MIN_STOP_MIN} min), "
            f"longest stop lasted {longest_stop['duration_min']:.1f} minutes."
        )

    narrative.append(f"Overall Route Health Score: {route_health_score:.1f}/100.")

    # ---------- Recommendations ----------
    recommendations = []

    if overspeed_pct > 5.0:
        recommendations.append(
            "Reduce overspeeding by reinforcing speed limits and driver training."
        )

    if idle_ratio > 0.2:
        recommendations.append(
            "High idle proportion detected; consider reducing engine-on idle at stops and signals."
        )

    if len(harsh_brake_events) > 0 or len(harsh_accel_events) > 0:
        recommendations.append(
            "Harsh driving behavior observed; review driving patterns for safety and fuel efficiency."
        )

    if len(stops) > 5:
        recommendations.append(
            "Frequent long stops detected; review trip scheduling and stop planning."
        )

    if not recommendations:
        recommendations.append(
            "Route execution appears efficient and safe; maintain current driving practices."
        )

    return {
        "meta": {
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "duration_hours": duration_hours,
            "total_readings": n,
            "sampling_interval_min": sampling_interval_min,
        },
        "movement_metrics": {
            "total_distance_km": total_distance_km,
            "avg_speed_kmph": avg_speed_kmph,
            "max_speed_kmph": max_speed_kmph,
            "idle_time_min": idle_time_min,
            "moving_time_min": moving_time_min,
            "idle_ratio": idle_ratio,
        },
        "driving_behaviour": {
            "overspeed_points": overspeed_points,
            "overspeed_pct": overspeed_pct,
            "harsh_brake_events": harsh_brake_events,
            "harsh_accel_events": harsh_accel_events,
        },
        "stops": stops,
        "graphs": graphs,
        "route_health_score": route_health_score,
        "ai_insights": {
            "narrative": narrative,
            "recommendations": recommendations,
        },
    }
