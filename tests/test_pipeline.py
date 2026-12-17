import numpy as np
import pandas as pd

import pytest

from imubalancepy import (analyze_data, analyze_folder, detect_name_source, exclusion, find_recordings,
                          recording_name, sampling_rate, split_constant, split_name, write_results)

HEADER = """sep=,
DeviceTag:,Xsens DOT
FirmwareVersion:,3.0.0
AppVersion:,2023.6.0
SyncStatus:,Un-synced
OutputRate:,60Hz
FilterProfile:,General
Measurement Mode:,Sensor fusion Mode - Complete(Quaternion)
StartTime: ,2025-01-01_00:00:00_000 CET
x

"""


def write_dot_csv(path, n=1800, fs=60, drop=(), offset=0.0, slope=0.0):
    """Synthetische DOT-Datei: Sensor x nach unten, ML-Schwankung 0.5 Hz.

    ``offset`` (m/s²) und ``slope`` (m/s² je s) fügen in ML Gleichanteil und Drift hinzu.
    """
    t = np.arange(n) / fs
    # x nach unten, y nach rechts, z nach hinten (Drehung 180° um die Erd-x-Achse
    # gefolgt von der Ausrichtung) -> Quaternion für Sensorachsen (Erd -z, -y, -x)
    from scipy.spatial.transform import Rotation
    rot = np.array([[0, 0, -1], [0, -1, 0], [-1, 0, 0]], dtype=float).T
    x, y, z, w = Rotation.from_matrix(rot).as_quat()
    acc_left = 0.1 * np.sin(2 * np.pi * 0.5 * t) + offset + slope * (t - t.mean())  # Erd-y = links
    data = pd.DataFrame({"PacketCounter": np.arange(1, n + 1), "SampleTimeFine": (t * 1e6).astype(np.int64),
                         "Quat_W": w, "Quat_X": x, "Quat_Y": y, "Quat_Z": z,
                         "FreeAcc_X": 0.0, "FreeAcc_Y": acc_left, "FreeAcc_Z": 0.0})
    data = data.drop(index=list(drop))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER + data.to_csv(index=False, float_format="%.6f", lineterminator="\n"), encoding="utf-8")


def test_analyze_folder(tmp_path):
    write_dot_csv(tmp_path / "in" / "A_1" / "rec.csv")
    write_dot_csv(tmp_path / "in" / "B_2" / "rec.csv", drop=range(900, 910))
    write_dot_csv(tmp_path / "in" / "dropOut" / "C" / "rec.csv")
    res = analyze_folder(tmp_path / "in", exclude=("dropOut",), out_dir=tmp_path / "out")
    assert (tmp_path / "out" / "balance_results.ods").exists()
    assert res["recording"].tolist() == ["A_1", "B_2"]
    assert "error" not in res
    assert (res["vertical_alignment"] < -0.99).all()
    np.testing.assert_allclose(res["rms_ml"], 0.1 / np.sqrt(2), rtol=0.01)
    np.testing.assert_allclose(res["rms_ap"], 0, atol=1e-6)
    assert res.loc[1, "n_interpolated"] == 10 and np.isclose(res.loc[1, "max_gap_s"], 10 / 60)
    assert {"rms_hf_ml", "rms_hf_ap", "peak_freq_ml", "peak_freq_ap"} <= set(res.columns)
    assert "rms_hf_ml" not in analyze_folder(tmp_path / "in", hf_band=None).columns


def test_highpass_and_detrend(tmp_path):
    from imubalancepy import analyze_recording
    path = tmp_path / "A_1" / "rec.csv"
    write_dot_csv(path, n=2400, offset=0.05, slope=0.004)
    sway = 0.1 / np.sqrt(2)
    default = analyze_recording(path)                     # Hochpass 0,1 Hz, Mittelwert
    assert default["highpass_hz"] == 0.1 and default["detrend"] == "mean"
    assert np.isclose(default["mean_ml"], 0.05, atol=0.002)
    assert np.isclose(default["rms_ml"], sway, rtol=0.03)
    assert default["drift_ml"] > 0.02
    moe = analyze_recording(path, highpass_hz=None, detrend="quadratic")  # wie Moe-Nilssen
    assert moe["highpass_hz"] is None and np.isclose(moe["rms_ml"], sway, rtol=0.01)
    assert np.isclose(moe["drift_ml"], default["drift_ml"], rtol=0.1)
    raw = analyze_recording(path, highpass_hz=None, detrend=None)
    assert raw["drift_ml"] == 0 and raw["rms_ml"] > moe["rms_ml"]


def test_sampling_rate_from_header_or_time():
    data = pd.DataFrame({"time": np.arange(10) / 100})
    assert sampling_rate(data, {"OutputRate": "60Hz"}) == 60
    assert np.isclose(sampling_rate(data), 100)


def test_exclusion_suggested(tmp_path):
    write_dot_csv(tmp_path / "in" / "A" / "rec.csv")
    write_dot_csv(tmp_path / "in" / "B" / "rec.csv", drop=range(900, 930))  # 0,5-s-Lücke, 2 % des Fensters
    res = analyze_folder(tmp_path / "in")
    assert res["exclude_suggested"].tolist() == [False, True]
    assert "Lücke" in res.loc[1, "exclude_reason"]
    assert np.isclose(res.loc[1, "max_gap_window_s"], 0.5)
    assert np.isclose(res.loc[1, "fraction_interpolated_window"], 30 / 1500)
    # Datensatz wird trotzdem ausgewertet
    assert np.isfinite(res.loc[1, "rms_2d"])


def test_exclusion_short_for_highpass():
    exclude, reason = exclusion(0, 0, True, duration_s=15.0, highpass_hz=0.1)
    assert exclude and "zu kurz für Hochpass" in reason
    assert not exclusion(0, 0, True, duration_s=25.0, highpass_hz=0.1)[0]
    assert not exclusion(0, 0, True, duration_s=15.0, highpass_hz=None)[0]


def test_exclusion_rules():
    assert exclusion(0.0, 0.0, True) == (False, "")
    assert exclusion(0.10, 0.1, True)[0]
    assert exclusion(0.01, 1.0, True)[0]
    assert not exclusion(0.0, 0.0, False)[0]
    assert exclusion(0.0, 0.0, False, require_complete=True)[0]


def test_frames_and_missing_orientation():
    fs, n = 60, 1800
    t = np.arange(n) / fs
    # Sensor aufrecht (x oben, y links, z hinten) = Erdsystem mit z hinten: Achsen (Erd z, Erd y, Erd -x)
    from scipy.spatial.transform import Rotation
    xyzw = Rotation.from_matrix(np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=float).T).as_quat()
    left = 0.1 * np.sin(2 * np.pi * 0.5 * t)
    acc_sensor = np.c_[np.full(n, 9.80665), left, np.zeros(n)]
    data = pd.DataFrame({"Quat_W": xyzw[3], "Quat_X": xyzw[0], "Quat_Y": xyzw[1], "Quat_Z": xyzw[2],
                         "Acc_X": acc_sensor[:, 0], "Acc_Y": acc_sensor[:, 1], "Acc_Z": acc_sensor[:, 2]})
    for frame in ("horizontal", "sensor"):
        res = analyze_data(data, fs, frame=frame, counter_col=None)
        assert res["orientation"] == "quaternion" and res["frame"] == frame
        np.testing.assert_allclose(res["rms_ml"], 0.1 / np.sqrt(2), rtol=0.01)
        np.testing.assert_allclose(res["rms_ap"], 0, atol=1e-9)
    no_orientation = data.drop(columns=["Quat_W", "Quat_X", "Quat_Y", "Quat_Z"])
    with pytest.raises(ValueError, match="Orientierungsdaten"):
        analyze_data(no_orientation, fs, counter_col=None)
    res = analyze_data(no_orientation, fs, frame="sensor", counter_col=None)
    assert res["orientation"] == "none" and res["vertical_alignment"] > 0.99
    np.testing.assert_allclose(res["rms_ml"], 0.1 / np.sqrt(2), rtol=0.01)


def test_split_name_and_recording_name(tmp_path):
    assert split_name("VP1_Boden") == ("VP1", "Boden")
    assert split_name("VP1_Boden_2") == ("VP1", "Boden_2")
    assert split_name("VP1") == ("VP1", None)
    assert split_name("VP1_") == ("VP1", None)
    assert recording_name(tmp_path / "VP1_A" / "x.csv", tmp_path) == "VP1_A"
    assert recording_name(tmp_path / "VP1_A.csv", tmp_path) == "VP1_A"


def test_dropout_ignored_case_insensitive(tmp_path):
    write_dot_csv(tmp_path / "in" / "VP1_A" / "rec.csv")
    write_dot_csv(tmp_path / "in" / "DROPOUT" / "VP1_A" / "rec.csv")
    write_dot_csv(tmp_path / "in" / "dropout" / "rec.csv")
    write_dot_csv(tmp_path / "in" / "skip" / "VP2_A" / "rec.csv")
    files, ignored = find_recordings(tmp_path / "in", exclude=("Skip",))
    assert len(files) == 1 and len(ignored) == 3
    res = analyze_folder(tmp_path / "in")
    assert sorted(res["recording"]) == ["VP1_A", "VP2_A"]
    assert sorted(res["participant"]) == ["VP1", "VP2"] and res["condition"].tolist() == ["A", "A"]


def test_name_source_auto_and_option(tmp_path):
    # Schema im Ordnernamen (Dateien wie von der DOT-App benannt)
    for name in ("VP1_A", "VP1_B", "VP2_A", "VP2_B"):
        write_dot_csv(tmp_path / "f" / name / f"Xsens DOT_2026_{name[-1]}{name[2]}.csv")
    files, _ = find_recordings(tmp_path / "f")
    assert detect_name_source(files, tmp_path / "f") == "folder"
    # Schema im Dateinamen, Ordner nach Datum
    for name in ("VP1_A", "VP1_B", "VP2_A", "VP2_B"):
        write_dot_csv(tmp_path / "d" / f"Tag_{name}" / f"{name}.csv")
    files, _ = find_recordings(tmp_path / "d")
    assert detect_name_source(files, tmp_path / "d") == "file"
    res = analyze_folder(tmp_path / "d")
    assert res["recording"].tolist() == ["VP1_A", "VP1_B", "VP2_A", "VP2_B"]
    assert (res["name_source"] == "file").all()
    res = analyze_folder(tmp_path / "d", name_from="folder")
    assert res["participant"].tolist() == ["Tag"] * 4
    with pytest.raises(ValueError):
        recording_name(files[0], tmp_path / "d", "xyz")


def test_write_results_sheets(tmp_path):
    res = pd.DataFrame({"recording": ["VP1_A", "VP2_A"], "participant": ["VP1", "VP2"],
                        "condition": ["A", "A"], "file": ["a.csv", "b.csv"],
                        "fs": [60.0, 60.0], "rms_ml": [0.1, 0.2], "error": [np.nan, np.nan]})
    data, constant = split_constant(res)
    assert list(data.columns) == ["recording", "participant", "condition", "file", "rms_ml"]
    assert set(constant) == {"fs", "error"}
    path = write_results(res, tmp_path / "out" / "r.ods", {"window_s": 25.0, "axes": ("x", "y", "z")})
    sheets = pd.read_excel(path, sheet_name=None, engine="odf")
    assert list(sheets) == ["Einstellungen und Konstanten", "Ergebnisse je Aufnahme",
                            "Erklärung der Variablen"]
    assert sheets["Ergebnisse je Aufnahme"]["rms_ml"].tolist() == [0.1, 0.2]
    meta = sheets["Einstellungen und Konstanten"].set_index("Variable")
    assert list(meta.columns) == ["Bereich", "Wert", "Einheit", "Erklärung"]
    assert meta.loc["fs", "Wert"] == 60 and meta.loc["window_s", "Wert"] == 25
    assert meta.loc["axes", "Wert"] == "x, y, z" and meta.loc["fs", "Einheit"] == "Hz"
    assert "imubalancepy" in meta.index
    legend = sheets["Erklärung der Variablen"].set_index("Variable")
    assert legend.loc["rms_ml", "Einheit"] == "m/s²"
    # eine Aufnahme: nichts wird verschoben
    assert split_constant(res.iloc[:1])[1] == {}


def test_generic_csv_matches_dot(tmp_path):
    """Dieselben Daten als allgemeine CSV (andere Spaltennamen, ohne Zähler) ergeben dieselben Werte."""
    import functools
    from imubalancepy import analyze_recording, read_dot_csv, read_imu_csv
    from imubalancepy.pipeline import main
    dot = tmp_path / "dot" / "A_1" / "rec.csv"
    write_dot_csv(dot)
    data, _ = read_dot_csv(dot)
    names = {"Quat_W": "qw", "Quat_X": "qx", "Quat_Y": "qy", "Quat_Z": "qz",
             "FreeAcc_X": "ax", "FreeAcc_Y": "ay", "FreeAcc_Z": "az"}
    generic = tmp_path / "csv" / "A_1" / "rec.csv"
    generic.parent.mkdir(parents=True)
    data.rename(columns=names)[["time", *names.values()]].to_csv(generic, sep=";", index=False)
    reader = functools.partial(read_imu_csv, fs=60, columns=names, sep=";")
    a, b = analyze_recording(dot), analyze_recording(generic, reader=reader)
    assert np.isclose(a["rms_ml"], b["rms_ml"]) and np.isclose(a["jerk"], b["jerk"])
    columns = [f"{k}={v}" for k, v in names.items()]
    main([str(tmp_path / "csv"), "--out", str(tmp_path / "out"), "--no-report", "--format", "csv",
          "--time-col", "time", "--csv-sep", ";", "--columns", *columns])
    meta = pd.read_excel(tmp_path / "out" / "balance_results.ods", sheet_name=None, engine="odf")
    text = " ".join(str(v) for df in meta.values() for v in df.to_numpy().ravel())
    assert "read_imu_csv(" in text
