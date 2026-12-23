"""Time synchronization and distance-domain lap reconstruction."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.signal import savgol_filter


class TelemetryError(ValueError):
    """A missing or incomplete lap cannot be reconstructed reliably."""


@dataclass(frozen=True)
class LapTrace:
    driver: str
    number: int
    lap_seconds: float
    samples: pd.DataFrame
    model_samples: pd.DataFrame


def _clean(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    if missing := set(["t", *columns]) - set(frame):
        raise TelemetryError(f"Missing channels: {', '.join(sorted(missing))}.")
    numeric = frame[["t", *columns]].apply(pd.to_numeric, errors="coerce")
    return (
        numeric.replace([np.inf, -np.inf], np.nan)
        .dropna()
        .drop_duplicates("t", keep="last")
        .sort_values("t")
        .reset_index(drop=True)
    )


def _validate_coverage(times: np.ndarray, duration: float, channel: str) -> None:
    interior = times[(times >= 0) & (times <= duration)]
    if (
        len(interior) < 8
        or interior[0] > 1.0
        or duration - interior[-1] > 1.0
        or np.diff(interior).max() > 3.0
    ):
        raise TelemetryError(f"Incomplete {channel} coverage for this lap.")


def _previous(query: np.ndarray, time: np.ndarray, values: np.ndarray) -> np.ndarray:
    indices = np.clip(np.searchsorted(time, query, side="right") - 1, 0, len(time) - 1)
    return values[indices]


def _geometry(position: pd.DataFrame, duration: float) -> tuple[np.ndarray, ...]:
    raw_t = position["t"].to_numpy()
    time = np.r_[0, raw_t[(raw_t > 0) & (raw_t < duration)], duration]
    x = np.interp(time, raw_t, position["x"])
    y = np.interp(time, raw_t, position["y"])
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    if arc[-1] < 100:
        raise TelemetryError("Positional data do not describe a complete circuit.")
    keep = np.r_[True, np.diff(arc) > 0.01]
    spacing = np.linspace(0, arc[-1], max(9, round(arc[-1] / 10) + 1))
    sx = savgol_filter(np.interp(spacing, arc[keep], x[keep]), 9, 3)
    sy = savgol_filter(np.interp(spacing, arc[keep], y[keep]), 9, 3)
    heading = np.unwrap(np.arctan2(np.gradient(sy), np.gradient(sx)))
    curvature = np.interp(arc, spacing, np.gradient(heading, spacing))
    return time, arc / arc[-1], curvature, x, y


def reconstruct(
    car: pd.DataFrame,
    position: pd.DataFrame,
    *,
    driver: str,
    number: int,
    duration: float,
    step_m: float = 8.0,
) -> LapTrace:
    """Accept lap-relative seconds, km/h, pedal percentage, state and planar metres."""
    if not np.isfinite(duration) or duration <= 0 or not np.isfinite(step_m) or step_m < 1:
        raise TelemetryError("Lap duration and distance step must be valid.")
    car = _clean(car, ["speed", "throttle", "brake", "gear"])
    car = car.loc[
        car["speed"].between(0, 420)
        & car["throttle"].between(0, 100)
        & car["brake"].isin([0, 1])
        & car["gear"].isin(range(9))
    ]
    position = _clean(position, ["x", "y"])
    ct = car["t"].to_numpy()
    _validate_coverage(ct, duration, "car telemetry")
    _validate_coverage(position["t"].to_numpy(), duration, "position")
    pt, progress, curvature, px, py = _geometry(position, duration)

    native = car.loc[car["t"].between(0, duration) & (car["t"] >= pt[0])].copy()
    native["progress"] = np.interp(native["t"], pt, progress)
    native["curvature"] = np.interp(native["t"], pt, curvature)
    native = native[["progress", "curvature", "throttle", "brake", "speed"]]

    time = np.r_[0, ct[(ct > 0) & (ct < duration)], duration]
    speed = np.interp(time, ct, car["speed"])
    distance = cumulative_trapezoid(speed / 3.6, time, initial=0)
    if distance[-1] < 100:
        raise TelemetryError("The car telemetry covers too little distance.")
    keep = np.r_[True, np.diff(distance) > 1e-6]
    grid = np.r_[np.arange(0, distance[-1], step_m), distance[-1]]
    elapsed = np.interp(grid, distance[keep], time[keep])
    # Keep the timing endpoint even if the integrated speed briefly reaches zero.
    elapsed[-1] = duration
    # Resample to a uniform time grid before smoothing and differentiation.
    regular_time = np.linspace(0, duration, max(9, round(duration * 5) + 1))
    regular_speed = np.interp(regular_time, ct, car["speed"]) / 3.6
    acceleration = np.gradient(savgol_filter(regular_speed, 7, 2), regular_time)
    samples = pd.DataFrame(
        {
            "distance": grid,
            "lap_fraction": grid / grid[-1],
            "time": elapsed,
            "x": np.interp(elapsed, pt, px) - (px.min() + px.max()) / 2,
            "y": np.interp(elapsed, pt, py) - (py.min() + py.max()) / 2,
            "speed": np.interp(elapsed, time, speed),
            "throttle": np.interp(elapsed, ct, car["throttle"]),
            "brake": _previous(elapsed, ct, car["brake"]).astype(bool),
            "gear": _previous(elapsed, ct, car["gear"]).astype(int),
            "acceleration": np.interp(elapsed, regular_time, acceleration),
        }
    )
    return LapTrace(driver, number, duration, samples, native.reset_index(drop=True))


def time_delta(reference: LapTrace, comparison: LapTrace) -> np.ndarray:
    """Comparison minus reference at equal fractional lap distance, in seconds."""
    base, other = reference.samples, comparison.samples
    return (
        np.interp(base["lap_fraction"], other["lap_fraction"], other["time"])
        - base["time"].to_numpy()
    )
