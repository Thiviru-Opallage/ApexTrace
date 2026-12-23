import pytest

from apextrace import source
from apextrace.learning import evaluate_speed


@pytest.mark.live
def test_british_qualifying_real_telemetry():
    loaded = source.load_session(2022, 10)
    laps = source.valid_laps(loaded, "Q3")
    hamilton = source.fastest_lap(laps, "HAM")
    assert 75 < hamilton.lap_seconds < 120
    assert 4500 < hamilton.samples["distance"].iloc[-1] < 7000
    assert hamilton.samples["speed"].max() > 250
    evaluation = evaluate_speed(source.training_laps(laps, maximum=12))
    assert set(evaluation.train_laps).isdisjoint(evaluation.test_laps)
    assert 0 <= evaluation.mae <= evaluation.rmse
