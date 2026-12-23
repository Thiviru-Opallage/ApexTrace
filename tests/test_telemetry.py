import numpy as np
import pandas as pd
import pytest

from apextrace.demo import demo_laps
from apextrace.telemetry import TelemetryError, reconstruct, time_delta


def straight_inputs():
    t = np.linspace(-0.25, 20.25, 83)
    car = pd.DataFrame({"t": t, "speed": 180, "throttle": 85, "brake": t < 10, "gear": 6})
    position = pd.DataFrame({"t": t + 0.1, "x": (t + 0.1) * 50, "y": 120})
    return car, position


def test_reconstruction_handles_order_and_preserves_discrete_states():
    car, position = straight_inputs()
    car = pd.concat([car, car.iloc[[17]], car.assign(t=np.nan).iloc[:1]]).iloc[::-1]
    trace = reconstruct(car, position, driver="TST", number=1, duration=20)
    frame = trace.samples
    assert frame.iloc[-1]["distance"] == pytest.approx(1000)
    assert frame["time"].iloc[[0, -1]].tolist() == [0, 20]
    assert frame["distance"].is_monotonic_increasing
    assert set(frame["brake"]) == {True, False}
    assert set(frame["gear"]) == {6}
    assert frame["x"].abs().max() == pytest.approx(500)
    assert frame["y"].abs().max() == 0
    assert frame["acceleration"].abs().max() < 1e-8


def test_position_features_do_not_depend_on_speed():
    car, position = straight_inputs()
    first = reconstruct(car, position, driver="TST", number=1, duration=20)
    second = reconstruct(car.assign(speed=200), position, driver="TST", number=1, duration=20)
    pd.testing.assert_frame_equal(
        first.model_samples.drop(columns="speed"), second.model_samples.drop(columns="speed")
    )
    assert first.samples["distance"].iloc[-1] != second.samples["distance"].iloc[-1]


def test_missing_coverage_reports_channel():
    car, position = straight_inputs()
    with pytest.raises(TelemetryError, match="position coverage"):
        reconstruct(car, position.iloc[:20], driver="TST", number=1, duration=20)


def test_delta_finishes_at_official_timing_difference():
    first, second = demo_laps()[:2]
    delta = time_delta(first, second)
    assert delta[0] == 0
    assert delta[-1] == pytest.approx(second.lap_seconds - first.lap_seconds)
