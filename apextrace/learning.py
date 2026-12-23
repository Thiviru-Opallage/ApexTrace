"""Unsupervised section analysis and grouped local-speed estimation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, silhouette_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from apextrace.telemetry import LapTrace

SECTION_FEATURES = ["speed", "acceleration", "brake", "throttle"]
SPEED_FEATURES = ["progress", "curvature", "throttle", "brake"]


@dataclass(frozen=True)
class SectionAnalysis:
    frame: pd.DataFrame
    profiles: pd.DataFrame
    silhouette: float | None


def classify_sections(
    trace: LapTrace, algorithm: str = "K-Means", clusters: int = 4, section_m: int = 60
) -> SectionAnalysis:
    """Group fixed-distance windows by standardized means of telemetry channels."""
    if section_m < 1:
        raise ValueError("Section length must be positive.")
    frame = trace.samples.copy()
    frame["section"] = (frame["distance"] // section_m).astype(int)
    windows = frame.groupby("section")[SECTION_FEATURES].mean()
    features = StandardScaler().fit_transform(windows)
    if algorithm == "K-Means":
        if not 2 <= clusters <= len(np.unique(features, axis=0)):
            raise ValueError("Too few distinct sections for the requested number of clusters.")
        with threadpool_limits(limits=1):
            labels = KMeans(n_clusters=clusters, n_init=20, random_state=27).fit_predict(features)
    elif algorithm == "DBSCAN":
        labels = DBSCAN(eps=0.85, min_samples=3).fit_predict(features)
    else:
        raise ValueError(f"Unknown clustering algorithm: {algorithm}")

    non_noise = labels != -1
    kept_labels = labels[non_noise]
    score = None
    if 1 < len(set(kept_labels)) < len(kept_labels):
        score = float(silhouette_score(features[non_noise], kept_labels))
    profiles = (
        windows.assign(cluster=labels)
        .groupby("cluster")
        .agg(
            windows=("speed", "size"),
            speed=("speed", "mean"),
            acceleration=("acceleration", "mean"),
            braking_share=("brake", "mean"),
            throttle=("throttle", "mean"),
        )
    )
    high_speed = float(windows["speed"].quantile(0.70))
    low_speed = float(windows["speed"].quantile(0.40))
    names = {}
    for label, row in profiles.iterrows():
        if label == -1:
            name = "Unassigned"
        elif row["braking_share"] >= 0.30:
            name = "Heavy braking"
        elif row["speed"] >= high_speed:
            name = "High-speed running"
        elif row["speed"] <= low_speed:
            name = "Technical running"
        elif row["acceleration"] > 1.0:
            name = "Acceleration"
        else:
            name = "Mixed running"
        names[label] = name if label == -1 else f"{label + 1} · {name}"

    profiles.insert(0, "profile", profiles.index.map(names))
    frame["cluster"] = frame["section"].map(dict(zip(windows.index, labels, strict=True)))
    frame["profile"] = frame["cluster"].map(names)
    return SectionAnalysis(frame, profiles, score)


@dataclass(frozen=True)
class SpeedEvaluation:
    mae: float
    rmse: float
    baseline_mae: float
    baseline_rmse: float
    train_laps: tuple[str, ...]
    test_laps: tuple[str, ...]
    predictions: pd.DataFrame


def evaluate_speed(traces: list[LapTrace]) -> SpeedEvaluation:
    """Evaluate on whole held-out laps from the same circuit and session."""
    samples = (
        pd.concat(
            [lap.model_samples.assign(lap_id=f"{lap.driver} #{lap.number}") for lap in traces],
            ignore_index=True,
        )
        if traces
        else pd.DataFrame()
    )
    if samples.empty or samples["lap_id"].nunique() < 4:
        raise ValueError("At least four distinct usable laps are needed for grouped evaluation.")
    x, y, groups = samples[SPEED_FEATURES], samples["speed"], samples["lap_id"]
    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=27)
    train, test = next(split.split(x, y, groups))
    model = RandomForestRegressor(
        n_estimators=120, min_samples_leaf=4, random_state=27, n_jobs=1
    ).fit(x.iloc[train], y.iloc[train])
    prediction = model.predict(x.iloc[test])
    baseline = DummyRegressor(strategy="median").fit(x.iloc[train], y.iloc[train])
    baseline_prediction = baseline.predict(x.iloc[test])
    actual = y.iloc[test]
    output = samples.iloc[test][["lap_id", "progress"]].assign(
        actual=actual.to_numpy(), predicted=prediction
    )
    return SpeedEvaluation(
        float(mean_absolute_error(actual, prediction)),
        float(root_mean_squared_error(actual, prediction)),
        float(mean_absolute_error(actual, baseline_prediction)),
        float(root_mean_squared_error(actual, baseline_prediction)),
        tuple(sorted(groups.iloc[train].unique())),
        tuple(sorted(groups.iloc[test].unique())),
        output,
    )
