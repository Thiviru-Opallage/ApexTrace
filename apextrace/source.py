"""FastF1 access and qualifying lap validation."""

import os
from pathlib import Path
from threading import Lock

import fastf1
import pandas as pd
from fastf1.core import Lap, Laps, Session

from apextrace.telemetry import LapTrace, TelemetryError, reconstruct

PHASES = {"Full qualifying": None, "Q1": 0, "Q2": 1, "Q3": 2}
_CACHE_LOCK = Lock()
_SESSION_LOCK = Lock()
_CACHE_READY = False


def _enable_cache() -> None:
    global _CACHE_READY
    with _CACHE_LOCK:
        if not _CACHE_READY:
            path = Path(os.environ.get("APEXTRACE_CACHE", ".cache/fastf1")).expanduser()
            path.mkdir(parents=True, exist_ok=True)
            fastf1.Cache.configure(cache_dir=str(path))
            _CACHE_READY = True


def event_schedule(year: int) -> pd.DataFrame:
    _enable_cache()
    schedule = fastf1.get_event_schedule(year, include_testing=False).copy()
    now = pd.Timestamp.now(tz="UTC")
    dates = pd.to_datetime(schedule["EventDate"], utc=True)
    return schedule.loc[(dates <= now) & schedule["F1ApiSupport"].eq(True)]


def load_session(year: int, round_number: int, session_type: str = "Q") -> Session:
    _enable_cache()
    with _SESSION_LOCK:
        session = fastf1.get_session(year, round_number, session_type)
        session.load(laps=True, telemetry=True, weather=False, messages=True)
    if session.laps.empty:
        raise TelemetryError("FastF1 returned no timing laps for this session.")
    return session


def valid_laps(session: Session, phase: str) -> Laps:
    selection = session.laps
    if (index := PHASES[phase]) is not None:
        selection = selection.split_qualifying_sessions()[index]
        if selection is None:
            return session.laps.iloc[:0]
    return selection.loc[
        selection["LapTime"].notna()
        & selection["IsAccurate"].eq(True)
        & selection["Deleted"].eq(False)
        & selection["PitInTime"].isna()
        & selection["PitOutTime"].isna()
        & selection["FastF1Generated"].eq(False)
    ]


def lap_trace(lap: Lap) -> LapTrace:
    start = lap["LapStartTime"]
    car = lap.get_car_data(pad=1, pad_side="both").rename(
        columns={"Speed": "speed", "Throttle": "throttle", "Brake": "brake", "nGear": "gear"}
    )
    position = lap.get_pos_data(pad=1, pad_side="both").rename(columns={"X": "x", "Y": "y"})
    car["t"] = (car["SessionTime"] - start).dt.total_seconds()
    position["t"] = (position["SessionTime"] - start).dt.total_seconds()
    position[["x", "y"]] = position[["x", "y"]] / 10.0
    return reconstruct(
        car,
        position,
        driver=str(lap["Driver"]),
        number=int(lap["LapNumber"]),
        duration=lap["LapTime"].total_seconds(),
    )


def fastest_lap(laps: Laps, driver: str) -> LapTrace:
    chosen = laps.loc[laps["Driver"].eq(driver)].nsmallest(1, "LapTime", keep="first")
    if chosen.empty:
        raise TelemetryError(f"No valid timed lap is available for {driver}.")
    # FastF1's row slicing preserves Lap and its session metadata.
    return lap_trace(laps.loc[chosen.index[0]])


def training_laps(laps: Laps, maximum: int = 24) -> list[LapTrace]:
    traces = []
    # Prefer one lap per driver before adding second laps, to diversify the dataset.
    ordered = laps.sort_values("LapTime").copy()
    ordered["_rank"] = ordered.groupby("Driver").cumcount()
    for index in ordered.sort_values("_rank", kind="stable").index:
        try:
            traces.append(lap_trace(laps.loc[index]))
        except (TelemetryError, KeyError, IndexError):
            continue
        if len(traces) == maximum:
            break
    return traces
