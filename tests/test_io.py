import numpy as np

from imubalancepy import read_dot_csv


def test_read_dot_csv(dot_csv):
    data, meta = read_dot_csv(dot_csv)
    assert meta["OutputRate"] == "60Hz"
    assert meta["StartTime"].startswith("2025-01-01")
    assert len(data) == 4
    assert {"Quat_W", "FreeAcc_Z", "time"} <= set(data.columns)
    # Überlauf des 32-Bit-Zählers zwischen Probe 2 und 3
    np.testing.assert_allclose(np.diff(data["time"]), 1 / 60, atol=1e-4)


def test_read_imu_csv(tmp_path):
    import pytest
    from imubalancepy import read_imu_csv
    path = tmp_path / "rec.csv"
    path.write_text("Gerät X\nzeit_ms;qw;qx;qy;qz;ax;ay;az\n"
                    "1000;1;0;0;0;0,1;0;0\n1010;1;0;0;0;0,2;0;0\n1020;1;0;0;0;0,3;0;0\n", encoding="utf-8")
    cols = {"Quat_W": "qw", "Quat_X": "qx", "Quat_Y": "qy", "Quat_Z": "qz",
            "FreeAcc_X": "ax", "FreeAcc_Y": "ay", "FreeAcc_Z": "az"}
    data, meta = read_imu_csv(path, columns=cols, time_col="zeit_ms", time_unit="ms", sep=";", decimal=",",
                              skiprows=1)
    np.testing.assert_allclose(data["time"], [0, 0.01, 0.02])
    np.testing.assert_allclose(data["FreeAcc_X"], [0.1, 0.2, 0.3])
    assert "OutputRate" not in meta
    data, meta = read_imu_csv(path, fs=100, columns=cols, sep=";", decimal=",", skiprows=1)
    assert meta["OutputRate"] == "100Hz" and "time" not in data
    with pytest.raises(ValueError):
        read_imu_csv(path, columns=cols, sep=";", decimal=",", skiprows=1)          # weder fs noch Zeit
    with pytest.raises(ValueError):
        read_imu_csv(path, fs=100, columns={"Quat_W": "fehlt"}, sep=";", skiprows=1)
