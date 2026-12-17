import numpy as np
import pandas as pd
import pytest

from imubalancepy.preprocessing import GRAVITY
from imubalancepy import (body_axes, body_axes_from_gravity, earth_to_sensor, euler_to_quat, fill_missing_samples,
                          free_acceleration, gap_summary, horizontal_frame, sensor_to_earth, to_horizontal_frame,
                          highpass, lowpass, middle_window, quat_multiply, to_body_frame, unwrap_counter)


def quat_about(axis, angle):
    """Quaternion (w, x, y, z) einer Drehung um eine Achse."""
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    return np.r_[np.cos(angle / 2), np.sin(angle / 2) * axis]


def test_unwrap_counter_gap_and_overflow():
    # Lücke (3 -> 6) und 16-Bit-Überlauf (65535 -> 0)
    assert unwrap_counter([1, 2, 3, 6]).tolist() == [0, 1, 2, 5]
    assert unwrap_counter([65534, 65535, 0, 1]).tolist() == [0, 1, 2, 3]


def test_fill_missing_samples():
    t = np.arange(100) / 60
    data = pd.DataFrame({"PacketCounter": np.arange(1, 101), "a": np.sin(2 * np.pi * 0.5 * t),
                         "Quat_W": 1.0, "Quat_X": 0.0, "Quat_Y": 0.0, "Quat_Z": 0.0})
    keep = np.ones(100, dtype=bool)
    keep[40:43] = False
    filled, interpolated = fill_missing_samples(data[keep])
    assert len(filled) == 100
    assert interpolated.sum() == 3 and interpolated[40:43].all()
    np.testing.assert_allclose(filled["a"], data["a"], atol=1e-4)
    np.testing.assert_allclose(np.linalg.norm(filled[["Quat_W", "Quat_X", "Quat_Y", "Quat_Z"]], axis=1), 1)
    assert gap_summary(interpolated, 60) == {"n_interpolated": 3, "max_gap_s": 3 / 60}


def test_quaternion_rotation():
    q = np.tile(quat_about([0, 0, 1], np.pi / 2), (2, 1))  # 90° um z
    assert np.allclose(quat_multiply(q[0], [1, 0, 0, 0]), q[0])
    acc = np.array([[1.0, 0, GRAVITY], [0, 1.0, GRAVITY]])
    earth = free_acceleration(q, acc)
    np.testing.assert_allclose(earth, [[0, 1, 0], [-1, 0, 0]], atol=1e-12)
    np.testing.assert_allclose(earth_to_sensor(q, earth), acc - [0, 0, GRAVITY], atol=1e-12)


@pytest.mark.parametrize("x_up", [True, False])
def test_body_frame_signs(x_up):
    # Person blickt in Erd-x-Richtung, links = Erd-y, oben = Erd-z.
    # Sensor: x vertikal, z nach hinten (Erd -x); x nach oben -> y nach links.
    rows = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]] if x_up else [[0, 0, -1], [0, -1, 0], [-1, 0, 0]]
    rot = np.array(rows, dtype=float).T  # Spalten: Sensorachsen im Erdsystem
    from scipy.spatial.transform import Rotation
    xyzw = Rotation.from_matrix(rot).as_quat()
    quat = np.tile(np.r_[xyzw[3], xyzw[:3]], (5, 1))
    index, signs, alignment = body_axes(quat)
    assert np.sign(alignment) == (1 if x_up else -1)
    # Bewegung nach oben, links und hinten im Erdsystem -> im Körpersystem alle positiv
    earth = np.tile([-0.3, 0.2, 0.1], (5, 1))
    body, _ = to_body_frame(earth_to_sensor(quat, earth), quat)
    np.testing.assert_allclose(body, np.tile([0.1, 0.2, 0.3], (5, 1)), atol=1e-12)


def test_body_axes_rejects_horizontal_axis():
    quat = np.tile([1.0, 0, 0, 0], (3, 1))  # Sensor = Erdsystem: x liegt horizontal
    with pytest.raises(ValueError):
        body_axes(quat)


def test_lowpass():
    fs = 60
    t = np.arange(600) / fs
    slow, fast = np.sin(2 * np.pi * 1 * t), np.sin(2 * np.pi * 25 * t)
    out = lowpass(slow + fast, fs, cutoff=10, order=5)
    np.testing.assert_allclose(out[60:-60], slow[60:-60], atol=0.02)
    np.testing.assert_array_equal(lowpass(slow, fs, cutoff=None), slow)
    with pytest.raises(ValueError):
        lowpass(slow, fs, cutoff=30)


def test_highpass():
    fs = 60
    t = np.arange(40 * fs) / fs
    sway = 0.1 * np.sin(2 * np.pi * 1 * t)
    x = 0.3 + 0.01 * (t - 20) + sway                  # Gleichanteil und lineare Drift
    out = highpass(x, fs, cutoff=0.1, order=2)
    mid = slice(10 * fs, 30 * fs)
    assert abs(out[mid].mean()) < 0.01
    np.testing.assert_allclose(out[mid], sway[mid], atol=0.01)
    np.testing.assert_array_equal(highpass(x, fs, cutoff=None), x)
    with pytest.raises(ValueError):
        highpass(x, fs, cutoff=0)


def test_middle_window():
    # Start = round(1975/2) - round(1500/2) - 1 = 237 (0-basiert), halbe Werte aufgerundet
    assert middle_window(1975, 60, 25) == slice(237, 1737)
    assert middle_window(1400, 60, 25) == slice(0, 1400)
    assert middle_window(1400, 60, None) == slice(0, 1400)


def sensor_quat(rows):
    """Quaternion (w, x, y, z) aus den Sensorachsen im Erdsystem (Zeilen x, y, z)."""
    from scipy.spatial.transform import Rotation
    xyzw = Rotation.from_matrix(np.array(rows, dtype=float).T).as_quat()
    return np.r_[xyzw[3], xyzw[:3]]


def test_horizontal_frame_removes_tilt():
    # Person blickt in Erd-x-Richtung (links = Erd-y). Sensor x nach unten, z nach hinten,
    # um 20° nach vorn gekippt (Drehung um die ML-Achse).
    upright = np.array([[0, 0, -1], [0, -1, 0], [-1, 0, 0]], dtype=float)
    from scipy.spatial.transform import Rotation
    tilt = Rotation.from_rotvec(np.radians(20) * np.array([0, 1, 0])).as_matrix()
    quat = np.tile(sensor_quat(upright @ tilt.T), (4, 1))
    earth = np.tile([-0.3, 0.2, 0.1], (4, 1))  # nach hinten, links, oben
    body, consistency = to_horizontal_frame(earth, quat)
    np.testing.assert_allclose(body, np.tile([0.1, 0.2, 0.3], (4, 1)), atol=1e-12)
    assert np.isclose(consistency, np.cos(np.radians(20)))
    frame, _ = horizontal_frame(quat)
    np.testing.assert_allclose(frame, [[0, 0, 1], [0, 1, 0], [-1, 0, 0]], atol=1e-12)
    # ohne Korrektur mischt die Neigung vertikal und AP
    body_sensor, _ = to_body_frame(earth_to_sensor(quat, earth), quat)
    assert not np.allclose(body_sensor, body)


def test_euler_to_quat_xsens_convention():
    # Gier 90°: Sensor-x zeigt nach Erd-y
    q = euler_to_quat([[0, 0, 90]])
    np.testing.assert_allclose(sensor_to_earth(q, [[1.0, 0, 0]]), [[0, 1, 0]], atol=1e-12)
    # Folge ZYX: R = Rz(Gier) Ry(Nick) Rx(Roll)
    from scipy.spatial.transform import Rotation
    roll, pitch, yaw = 10.0, -20.0, 30.0
    expected = (Rotation.from_euler("z", yaw, degrees=True) * Rotation.from_euler("y", pitch, degrees=True)
                * Rotation.from_euler("x", roll, degrees=True)).as_matrix()
    q = euler_to_quat([[roll, pitch, yaw]])
    np.testing.assert_allclose(sensor_to_earth(np.repeat(q, 3, 0), np.eye(3)), expected.T, atol=1e-12)


def test_body_axes_from_gravity():
    acc = np.tile([-9.8, 0.5, 1.0], (10, 1))  # x zeigt nach unten
    index, signs, alignment = body_axes_from_gravity(acc)
    assert alignment < -0.9 and signs.tolist() == [-1.0, -1.0, 1.0]
    with pytest.raises(ValueError):
        body_axes_from_gravity(np.tile([0.0, 9.8, 0.0], (10, 1)))
