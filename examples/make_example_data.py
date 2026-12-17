"""Erzeugt künstliche Beispieldaten im CSV-Format der Xsens-DOT-App (2023.6).

Die Daten sind simuliert und stammen von keiner Person. Sie ahmen Aufnahmen mit einem
Sensor am Rücken auf Höhe L5 nach: 60 Hz, Quaternion und ``FreeAcc`` (Erdsystem ENU,
ohne Erdbeschleunigung), Sensorachse x nach unten, z nach hinten, 26–37 s je Aufnahme.

Aufbau
------
- Personen ``VP1`` … ``VP8``, Bedingungen ``Boden``, ``Matte`` und ``Tandem``; die
  Schwankung nimmt in dieser Reihenfolge zu.
- Ordner ``data/<Person>_<Bedingung>/Xsens DOT_<Zeitstempel>.csv``.
- Absichtliche Auffälligkeiten, damit der Report seine Hinweise zeigt: ``VP3_matte``
  (Schreibvariante), ``VP5`` ohne ``Tandem``, ``VP7_Tandm`` (Schreibfehler), eine
  Aufnahme mit fehlenden Proben (``VP6_Matte``) und ein Ordner ``dropOut``.

Aufruf (aus dem Projektordner)::

    uv run python examples/make_example_data.py
"""

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

FS = 60.0
HEADER = """sep=,
DeviceTag:,Xsens DOT
FirmwareVersion:,3.0.0
AppVersion:,2023.6.0
SyncStatus:,Un-synced
OutputRate:,60Hz
FilterProfile:,General
Measurement Mode:,Sensor fusion Mode - Complete(Quaternion)
StartTime: ,{start}
Beispieldaten (simuliert) – IMUBalancePy

PacketCounter,SampleTimeFine,Quat_W,Quat_X,Quat_Y,Quat_Z,FreeAcc_X,FreeAcc_Y,FreeAcc_Z
"""

# RMS der horizontalen Beschleunigung (AP, ML) in m/s² je Bedingung
SWAY_RMS = {"Boden": (0.09, 0.09), "Matte": (0.13, 0.14), "Tandem": (0.15, 0.22)}


def band_noise(rng, n, fs, low, high, rms):
    """Bandbegrenztes Rauschen mit vorgegebenem RMS."""
    sos = butter(4, [low, high], btype="band", fs=fs, output="sos")
    x = sosfiltfilt(sos, rng.standard_normal(n + 400))[200:-200]
    return x * rms / x.std()


def matrix_to_quat(m):
    """Rotationsmatrix (Spalten = Sensorachsen im Erdsystem) → Quaternion (W, X, Y, Z)."""
    w = np.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - m[0, 0] + m[1, 1] - m[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - m[0, 0] - m[1, 1] + m[2, 2])) / 2
    x = np.copysign(x, m[2, 1] - m[1, 2])
    y = np.copysign(y, m[0, 2] - m[2, 0])
    z = np.copysign(z, m[1, 0] - m[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def rot(axis, angle):
    """Rotationsmatrix um eine Achse (Rodrigues)."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def simulate(rng, condition, duration):
    """Simuliert Quaternion und FreeAcc einer Aufnahme."""
    n = int(round(duration * FS))
    rms_ap, rms_ml = SWAY_RMS[condition]
    person_scale = rng.uniform(0.75, 1.3)
    a_ap = band_noise(rng, n, FS, 0.1, 1.0, 0.7 * rms_ap * person_scale) + band_noise(rng, n, FS, 1.0, 3.5, 0.7 * rms_ap * person_scale)
    a_ml = band_noise(rng, n, FS, 0.1, 1.0, 0.7 * rms_ml * person_scale) + band_noise(rng, n, FS, 1.0, 3.5, 0.7 * rms_ml * person_scale)
    a_v = band_noise(rng, n, FS, 0.1, 3.5, 0.08)
    # schmalbandige Komponente bei 5–7 Hz (vgl. Dokumentation, Abschnitt Tiefpass)
    f_hf = rng.uniform(5.0, 7.0)
    t = np.arange(n) / FS
    a_ml += 0.03 * np.sin(2 * np.pi * f_hf * t + rng.uniform(0, 2 * np.pi)) * (1 + 0.3 * band_noise(rng, n, FS, 0.1, 1.0, 1.0))
    noise = rng.normal(0, 0.012, (n, 3))

    heading = rng.uniform(0, 2 * np.pi)
    forward = np.array([np.cos(heading), np.sin(heading), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    left = np.cross(up, forward)
    back = -forward
    acc = np.outer(a_ap, back) + np.outer(a_ml, left) + np.outer(a_v, up) + noise

    # Grundorientierung: x nach unten, z nach hinten, y = z × x
    base = np.column_stack([-up, np.cross(back, -up), back])
    lean = rot(left, np.deg2rad(rng.choice([-1, 1]) * rng.uniform(4, 22)))  # Neigung des Beckens nach vorn/hinten
    roll = rot(forward, np.deg2rad(rng.uniform(-3, 3)))
    sway_ap = np.deg2rad(band_noise(rng, n, FS, 0.05, 1.0, 1.5))
    sway_ml = np.deg2rad(band_noise(rng, n, FS, 0.05, 1.0, 1.2))
    quat = np.array([matrix_to_quat(rot(left, sway_ap[i]) @ rot(forward, sway_ml[i]) @ lean @ roll @ base)
                     for i in range(n)])
    return quat, acc


def write_recording(path, quat, acc, start, counter0, drop=()):
    """Schreibt eine Aufnahme im Exportformat; Indizes in ``drop`` fehlen (Paketverlust)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(quat)
    keep = np.setdiff1d(np.arange(n), np.asarray(drop, int))
    t0 = 3_000_000_000 + counter0 * 16_667
    lines = [HEADER.format(start=start.strftime("%Y-%m-%d_%H:%M:%S_") + f"{start.microsecond // 1000:03d} CET")]
    for i in keep:
        stf = int(t0 + round(i * 1e6 / FS)) % 2**32
        q, a = quat[i], acc[i]
        lines.append(f"{counter0 + i},{stf},{q[0]:.6f},{q[1]:.6f},{q[2]:.6f},{q[3]:.6f},"
                     f"{a[0]:.6f},{a[1]:.6f},{a[2]:.6f}\n")
    path.write_text("".join(lines), encoding="utf-8", newline="\n")


def main(out=Path(__file__).parent / "data", seed=2026):
    rng = np.random.default_rng(seed)
    start = datetime(2026, 3, 2, 9, 0, 0)
    plan = []
    for p in range(1, 9):
        for cond in ("Boden", "Matte", "Tandem"):
            name = f"VP{p}_{cond}"
            if p == 5 and cond == "Tandem":
                continue  # fehlende Bedingung
            if p == 3 and cond == "Matte":
                name = "VP3_matte"  # Schreibvariante
            if p == 7 and cond == "Tandem":
                name = "VP7_Tandm"  # Schreibfehler
            plan.append((name, cond, ""))
    plan.append(("VP2_Boden", "Boden", "dropOut"))  # verworfene Wiederholung
    for name, cond, sub in plan:
        start += timedelta(seconds=float(rng.uniform(60, 240)), milliseconds=float(rng.integers(0, 999)))
        quat, acc = simulate(rng, cond, rng.uniform(26.5, 36.5))
        drop = ()
        if name == "VP6_Matte":
            drop = np.concatenate([np.arange(700, 712), rng.choice(np.arange(100, len(quat) - 100), 30, replace=False)])
        stamp = start.strftime("%Y%m%d_%H%M%S_") + f"{start.microsecond // 1000:03d}"
        folder = out / sub / name if sub else out / name
        write_recording(folder / f"Xsens DOT_{stamp}.csv", quat, acc, start, int(rng.integers(1, 5000)), drop)
    print(f"{len(plan)} Aufnahmen in {out}")


if __name__ == "__main__":
    main()
