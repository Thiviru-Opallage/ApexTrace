"""Deterministic synthetic telemetry for offline exploration."""

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from apextrace.telemetry import LapTrace, reconstruct

DEMO_DRIVERS = ("ALX", "KAI", "MIA", "NOA", "REN", "SOL")
DEMO_NAME = "Meridian Circuit"


def demo_laps() -> list[LapTrace]:
    controls = (
        np.array(
            [
                [0, 0],
                [570, -35],
                [900, -20],
                [1030, 75],
                [985, 185],
                [780, 220],
                [685, 355],
                [800, 475],
                [750, 565],
                [510, 530],
                [355, 570],
                [120, 685],
                [-105, 640],
                [-230, 485],
                [-190, 340],
                [-266, 246],
                [-235, 100],
                [-140, 25],
                [0, 0],
            ]
        )
        * 1.6
    )
    knots = np.r_[0, np.cumsum(np.linalg.norm(np.diff(controls, axis=0), axis=1))]
    spline = CubicSpline(knots, controls, bc_type="periodic")
    path = spline(np.linspace(0, knots[-1], 1600))
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    fraction = distance / distance[-1]
    corners = (
        (0.28, 0.020, 188),
        (0.38, 0.029, 151),
        (0.47, 0.017, 204),
        (0.56, 0.021, 144),
        (0.72, 0.034, 141),
        (0.84, 0.017, 162),
        (0.93, 0.022, 230),
    )
    traces = []
    for i, driver in enumerate(DEMO_DRIVERS):
        for lap_index in range(2):
            loss = np.zeros_like(fraction)
            for center, spread, depth in corners:
                offset = fraction - center - i * 0.001
                width = np.where(offset < 0, spread * 0.68, spread * 1.45)
                loss += (depth - i * 2) * np.exp(-0.5 * (offset / width) ** 2)
            speed = 325 - loss + i * 2 - lap_index * 4 + 4 * np.sin(fraction * 42 + i)
            time = cumulative_trapezoid(3.6 / speed, distance, initial=0)
            acceleration = np.gradient(speed / 3.6, time)
            brake = acceleration < -3.8
            throttle = np.clip(62 + acceleration * 10 - loss * 0.2, 0, 100)
            throttle[brake] = 0
            gear = np.clip(np.digitize(speed, [80, 103, 130, 160, 196, 232, 271, 304]), 1, 8)
            car_t = np.arange(-0.08, time[-1] + 0.21, 0.24)
            pos_t = np.arange(-0.11, time[-1] + 0.21, 0.20)
            index = np.clip(np.searchsorted(time, car_t, side="right") - 1, 0, len(time) - 1)
            car = pd.DataFrame(
                {
                    "t": car_t,
                    "speed": np.interp(car_t, time, speed),
                    "throttle": np.interp(car_t, time, throttle),
                    "brake": brake[index],
                    "gear": gear[index],
                }
            )
            offset = gaussian_filter1d(np.sin(distance / 110) * i * 0.3, 4)
            position = pd.DataFrame(
                {
                    "t": pos_t,
                    "x": np.interp(pos_t, time, path[:, 0] + offset),
                    "y": np.interp(pos_t, time, path[:, 1] - offset),
                }
            )
            traces.append(
                reconstruct(
                    car,
                    position,
                    driver=driver,
                    number=lap_index + 3,
                    duration=float(time[-1]),
                )
            )
    return traces
