import numpy as np
import pytest

from apextrace.charts import circuit_map, static_circuit
from apextrace.demo import demo_laps
from apextrace.learning import SPEED_FEATURES, classify_sections, evaluate_speed


@pytest.fixture(scope="module")
def laps():
    return demo_laps()


@pytest.mark.parametrize("algorithm", ["K-Means", "DBSCAN"])
def test_section_labels_cover_the_full_lap(laps, algorithm):
    report = classify_sections(laps[0], algorithm)
    assert report.frame["profile"].notna().all()
    assert report.profiles["windows"].sum() == report.frame["section"].nunique()
    assert report.silhouette is None or -1 <= report.silhouette <= 1
    assert len(circuit_map(report.frame, "Sections").data) > 2


def test_regression_holds_out_whole_laps_and_uses_allowed_features(laps):
    assert set(SPEED_FEATURES) == {"progress", "curvature", "throttle", "brake"}
    report = evaluate_speed(laps)
    assert set(report.train_laps).isdisjoint(report.test_laps)
    assert set(report.predictions["lap_id"]) == set(report.test_laps)
    assert 0 <= report.mae <= report.rmse
    assert report.rmse < report.baseline_rmse
    assert np.isfinite(report.predictions["predicted"]).all()


def test_small_regression_dataset_is_rejected(laps):
    with pytest.raises(ValueError, match="four distinct"):
        evaluate_speed(laps[:3])


def test_static_map_contains_colored_segments(laps):
    import matplotlib.pyplot as plt

    figure = static_circuit(laps[0])
    assert len(figure.axes[0].collections[0].get_segments()) == len(laps[0].samples) - 1
    plt.close(figure)
