import numpy as np

import pytest
from imubalancepy import balance_parameters, band_parameters, remove_trend


def test_constant_acceleration():
    acc = np.tile([0.0, 0.3, 0.4], (100, 1))
    p = balance_parameters(acc, 50, detrend=None)
    assert np.isclose(p["rms_2d"], 0.5) and np.isclose(p["rms_3d"], 0.5)
    assert np.isclose(p["rms_ml"], 0.3) and np.isclose(p["rms_ap"], 0.4)
    assert p["path_velocity_2d"] == 0 and p["jerk"] == 0


def test_trend_removal_options():
    fs, t = 50, np.arange(0, 20, 1 / 50)
    acc = np.zeros((len(t), 3))
    drift = 0.02 * (t - 10) + 0.001 * (t - 10) ** 2           # langsame Drift (quadratisch)
    acc[:, 1] = 0.3 + drift + 0.1 * np.sin(2 * np.pi * 1.0 * t)   # Gleichanteil 0,3 m/s² in ML
    p = balance_parameters(acc, fs, detrend="quadratic")
    q = balance_parameters(acc, fs, detrend=None)
    m = balance_parameters(acc, fs)  # Standard: nur Mittelwert
    assert np.isclose(m["mean_ml"], acc[:, 1].mean()) and np.isclose(m["rms_ml"], np.std(acc[:, 1]))
    assert np.isclose(p["mean_ml"], acc[:, 1].mean()) and np.isclose(p["mean_ap"], 0)
    assert np.isclose(p["rms_ml"], 0.1 / np.sqrt(2), rtol=1e-2)
    assert np.isclose(p["rms_2d"], p["rms_ml"])
    assert np.isclose(p["drift_ml"], np.std(drift), rtol=0.05) and np.isclose(m["drift_ml"], 0, atol=1e-12)
    assert q["rms_ml"] > m["rms_ml"] > p["rms_ml"]
    assert p["path_velocity_2d"] == q["path_velocity_2d"] and p["jerk"] == q["jerk"]


def test_remove_trend():
    t = np.linspace(0, 1, 101)
    x = np.column_stack([1 + 2 * t + 3 * t**2, np.ones_like(t)])
    res, trend = remove_trend(x, "quadratic")
    np.testing.assert_allclose(res, 0, atol=1e-12)
    np.testing.assert_allclose(trend, x)
    res, trend = remove_trend(x[:, 0])
    assert np.isclose(res.mean(), 0) and res.shape == (101,)
    res, trend = remove_trend(x, None)
    np.testing.assert_allclose(res, x) and np.testing.assert_allclose(trend, 0)
    with pytest.raises(ValueError):
        remove_trend(x, "cubic")


def test_sine_against_analytic_values():
    fs, f, amp = 1000, 1.0, 0.2
    t = np.arange(0, 20, 1 / fs)
    acc = np.zeros((len(t), 3))
    acc[:, 2] = amp * np.sin(2 * np.pi * f * t)  # AP
    p = balance_parameters(acc, fs)
    omega = 2 * np.pi * f
    assert np.isclose(p["rms_ap"], amp / np.sqrt(2), rtol=1e-3)
    assert np.isclose(p["path_velocity_2d"], amp * omega * 2 / np.pi, rtol=1e-3)
    assert np.isclose(p["jerk"], 0.5 * (amp * omega) ** 2 / 2, rtol=1e-3)



def test_band_parameters_sine():
    fs = 60.0
    t = np.arange(int(30 * fs)) / fs
    acc = np.zeros((len(t), 3))
    acc[:, 1] = 0.2 * np.sin(2 * np.pi * 6.0 * t) + 0.5 * np.sin(2 * np.pi * 1.0 * t)  # ML: 6 Hz im Band
    acc[:, 2] = 0.5 * np.sin(2 * np.pi * 1.0 * t)                                        # AP: nur 1 Hz
    res = band_parameters(acc, fs)
    assert res["rms_hf_ml"] == pytest.approx(0.2 / np.sqrt(2), rel=0.05)
    assert res["peak_freq_ml"] == pytest.approx(6.0, abs=0.25)
    assert res["rms_hf_ap"] < 0.01


def test_band_parameters_invalid_band():
    with pytest.raises(ValueError):
        band_parameters(np.zeros((600, 3)), 60.0, band=(4.0, 40.0))
