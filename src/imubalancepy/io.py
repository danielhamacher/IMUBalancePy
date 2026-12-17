"""Einlesen von IMU-Rohdaten."""
# Datenformat und Koordinatensysteme der Xsens DOT:
# Movella Inc. (2023). Xsens DOT user manual (Document XD0502P, Revision I).
# https://www.movella.com/hubfs/Xsens%20DOT%20User%20Manual.pdf
from pathlib import Path

import pandas as pd

DOT_TICKS_PER_S = 1e6  # SampleTimeFine der Xsens DOT in Mikrosekunden


def read_dot_csv(path, header_lines=11, encoding="utf-8"):
    """Liest eine CSV-Exportdatei der Xsens-DOT-App.

    Parameters
    ----------
    path : str or Path
        Pfad zur CSV-Datei.
    header_lines : int, optional
        Anzahl der Kopfzeilen vor der Spaltenzeile (Standard 11 bei App 2023.6).
    encoding : str, optional
        Zeichenkodierung der Datei.

    Returns
    -------
    data : pandas.DataFrame
        Messwerte (Spalten wie in der Datei, z. B. ``Quat_W`` … ``FreeAcc_Z``) und
        zusätzlich ``time`` in s ab der ersten Probe (aus ``SampleTimeFine``,
        Überlauf des 32-Bit-Zählers berücksichtigt).
    meta : dict
        Kopfangaben der Datei (z. B. ``OutputRate``, ``StartTime``) sowie ``file``.

    Notes
    -----
    ``FreeAcc`` ist die Beschleunigung im lokalen Erdsystem (ENU, z nach oben) ohne
    Erdbeschleunigung; das Quaternion (W, X, Y, Z) beschreibt die Orientierung des
    Sensorsystems gegenüber dem Erdsystem; ``SampleTimeFine`` zählt µs und läuft bei 2³²
    über (Movella Inc., 2023, Abschnitte 4.1, 4.2.4, 4.2.5).

    References
    ----------
    Movella Inc. (2023). *Xsens DOT user manual* (Document XD0502P, Revision I).
    https://www.movella.com/hubfs/Xsens%20DOT%20User%20Manual.pdf
    """
    path = Path(path)
    meta = {"file": path.name}
    with path.open(encoding=encoding) as fh:
        for _ in range(header_lines):
            line = fh.readline().strip()
            key, sep, value = line.partition(",")
            if sep and key.rstrip().endswith(":"):
                meta[key.rstrip().rstrip(":").strip()] = value.strip()
    data = pd.read_csv(path, skiprows=header_lines, encoding=encoding)
    ticks = data["SampleTimeFine"].astype("int64")
    ticks = ticks + (ticks.diff() < 0).cumsum() * 2**32
    data["time"] = (ticks - ticks.iloc[0]) / DOT_TICKS_PER_S
    return data, meta


TIME_UNITS = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}


def read_imu_csv(path, fs=None, columns=None, time_col=None, time_unit="s", sep=",", decimal=".",
                 skiprows=0, encoding="utf-8"):
    """Liest eine allgemeine CSV-Datei einer IMU (eine Zeile je Probe).

    Die Spalten werden auf die Namen der Pipeline umbenannt, sodass
    :func:`imubalancepy.analyze_data` sie findet: Orientierung ``Quat_W``, ``Quat_X``,
    ``Quat_Y``, ``Quat_Z`` (oder ``Euler_X``, ``Euler_Y``, ``Euler_Z`` in Grad),
    Beschleunigung ``FreeAcc_X/Y/Z`` (freie Beschleunigung im Erdsystem) oder ``Acc_X/Y/Z``
    (im Sensorsystem mit Erdbeschleunigung), optional ``PacketCounter``.

    Parameters
    ----------
    path : str or Path
        Pfad zur CSV-Datei.
    fs : float, optional
        Abtastrate in Hz. Ohne Angabe wird sie aus ``time_col`` bestimmt.
    columns : dict, optional
        Zuordnung Name der Pipeline → Spaltenname in der Datei, z. B.
        ``{"Quat_W": "qw", "FreeAcc_X": "ax"}``. Spalten, die schon so heißen, brauchen
        keinen Eintrag.
    time_col : str, optional
        Spalte mit der Zeit; wird in ``time`` (s ab der ersten Probe) umgerechnet.
    time_unit : {"s", "ms", "us", "ns"}, optional
        Einheit von ``time_col``.
    sep, decimal : str, optional
        Spalten- und Dezimaltrennzeichen (deutsche Exporte z. B. ``sep=";"``,
        ``decimal=","``).
    skiprows : int, optional
        Zeilen vor der Kopfzeile mit den Spaltennamen.
    encoding : str, optional
        Zeichenkodierung der Datei.

    Returns
    -------
    data : pandas.DataFrame
        Messwerte mit den Spaltennamen der Pipeline und ggf. ``time`` in s.
    meta : dict
        ``file`` und, wenn ``fs`` angegeben ist, ``OutputRate`` (z. B. ``"100Hz"``).

    Raises
    ------
    ValueError
        Wenn eine zugeordnete Spalte fehlt, die Zeiteinheit unbekannt ist oder weder ``fs``
        noch ``time_col`` angegeben ist.

    Notes
    -----
    Das Quaternion muss die Orientierung des Sensorsystems gegenüber einem Erdsystem mit
    einer nach oben zeigenden Achse beschreiben (Standard z, sonst ``earth_up`` in
    :func:`imubalancepy.analyze_data`), mit dem Realteil als ``Quat_W``. Andere
    Konventionen (z. B. Nord-Ost-unten) vorher umrechnen.
    """
    path = Path(path)
    if fs is None and time_col is None:
        raise ValueError("Abtastrate fs oder Zeitspalte time_col angeben.")
    if time_unit not in TIME_UNITS:
        raise ValueError(f"time_unit muss {list(TIME_UNITS)} sein, nicht {time_unit!r}.")
    data = pd.read_csv(path, sep=sep, decimal=decimal, skiprows=skiprows, encoding=encoding)
    data.columns = [str(c).strip() for c in data.columns]
    columns = dict(columns or {})
    missing = [c for c in [*columns.values(), *([time_col] if time_col else [])] if c not in data]
    if missing:
        raise ValueError(f"Spalten fehlen in {path.name}: {', '.join(missing)}")
    time = None
    if time_col is not None:
        t = data[time_col].astype(float) * TIME_UNITS[time_unit]
        time = (t - t.iloc[0]).to_numpy()
    data = data.rename(columns={file_col: name for name, file_col in columns.items()})
    if time is not None:
        data["time"] = time
    meta = {"file": path.name}
    if fs is not None:
        meta["OutputRate"] = f"{fs:g}Hz"
    return data, meta
