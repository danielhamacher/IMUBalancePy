"""Auswertung einzelner Aufnahmen und ganzer Ordner, Kommandozeile."""
import argparse
import functools
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .balance import balance_parameters, band_parameters, remove_trend
from .io import TIME_UNITS, read_dot_csv, read_imu_csv
from .preprocessing import (GRAVITY, body_axes, body_axes_from_gravity, earth_to_sensor, euler_to_quat,
                            fill_missing_samples, free_acceleration, gap_summary, highpass, lowpass, middle_window,
                            to_horizontal_frame)

QUAT_COLS = ("Quat_W", "Quat_X", "Quat_Y", "Quat_Z")
EULER_COLS = ("Euler_X", "Euler_Y", "Euler_Z")  # Roll, Nick, Gier in Grad (Annahme zu den Spaltennamen)
FREE_ACC_COLS = ("FreeAcc_X", "FreeAcc_Y", "FreeAcc_Z")
ACC_COLS = ("Acc_X", "Acc_Y", "Acc_Z")

# Standardschwellen des Ausschlussvorschlags; Begründung in docs/dokumentation.qmd
MAX_INTERPOLATED_FRACTION = 0.02
MAX_GAP_S = 0.1
MIN_HIGHPASS_CYCLES = 2.0  # Mindestzahl Schwingungen der Hochpass-Grenzfrequenz je Aufnahme

# Standardband für den schnellen Anteil (band_parameters); Begründung in docs/dokumentation.qmd
HF_BAND = (4.0, 9.0)

# Unterordner mit verworfenen Messungen, immer übersprungen (Groß-/Kleinschreibung egal)
IGNORED_FOLDERS = ("dropOut",)

# Ergebnisdatei, Tabellenblätter und Spalten, die immer bei den Ergebnissen je Aufnahme bleiben
RESULTS_FILE = "balance_results.ods"
SHEET_CONSTANT = "Einstellungen und Konstanten"
SHEET_DATA = "Ergebnisse je Aufnahme"
SHEET_VARIABLES = "Erklärung der Variablen"
ID_COLS = ("recording", "participant", "condition", "file")

# Einheit und Erklärung der Variablen in der Ergebnistabelle (Name → (Einheit, Erklärung))
VARIABLES = {
    # Kennung
    "recording": ("", "Name der Aufnahme (Person_Bedingung)"),
    "participant": ("", "Kennung der Person (Teil des Namens vor dem ersten Trennzeichen)"),
    "condition": ("", "Bedingung (Teil des Namens nach dem ersten Trennzeichen)"),
    "name_source": ("", "Quelle des Namens: folder = Ordnername, file = Dateiname"),
    "file": ("", "Datei relativ zum Eingabeordner"),
    # Bezugssystem
    "frame": ("", "Bezugssystem: horizontal = mit Neigungskorrektur, sensor = Sensorachsen"),
    "orientation": ("", "Quelle der Orientierung: quaternion, euler oder none"),
    "heading_consistency": ("0–1", "Gleichbleiben der horizontalen Richtung der AP-Sensorachse "
                            "(1 = Richtung konstant)"),
    "vertical_alignment": ("−1–1", "Mittlere vertikale Komponente der vertikalen Sensorachse "
                           "(negativ = Achse zeigt nach unten)"),
    "sensor_tilt_deg": ("°", "Neigung der vertikalen Sensorachse gegen die Lotrichtung"),
    # Datenqualität
    "fs": ("Hz", "Abtastrate"),
    "lowpass_hz": ("Hz", "Grenzfrequenz des Tiefpasses (leer = ungefiltert)"),
    "n_total": ("Proben", "Länge der Aufnahme nach Ergänzen fehlender Proben"),
    "n_interpolated": ("Proben", "Ergänzte (fehlende) Proben in der ganzen Aufnahme"),
    "max_gap_s": ("s", "Längste Lücke in der ganzen Aufnahme"),
    "n_interpolated_window": ("Proben", "Ergänzte Proben im Analysefenster"),
    "fraction_interpolated_window": ("Anteil 0–1", "Anteil ergänzter Proben im Analysefenster"),
    "max_gap_window_s": ("s", "Längste Lücke im Analysefenster"),
    "window_complete": ("", "Aufnahme lang genug für das ganze Analysefenster"),
    "exclude_suggested": ("", "Ausschluss vorgeschlagen (Schwellen max_fraction, max_gap, min_highpass_cycles)"),
    "exclude_reason": ("", "Grund des Ausschlussvorschlags"),
    "n_samples": ("Proben", "Proben im Analysefenster"),
    "duration_s": ("s", "Dauer des Analysefensters"),
    "mean_ml": ("m/s²", "Mittelwert der mediolateralen Beschleunigung im Fenster (Gleichanteil, "
                "z. B. durch einen kleinen Fehler der Lotrichtung)"),
    "mean_ap": ("m/s²", "Mittelwert der anteroposterioren Beschleunigung im Fenster (Gleichanteil)"),
    # Kennwerte
    "drift_ml": ("m/s²", "RMS des entfernten langsamen Anteils (Drift; Hochpass und detrend), "
                 "mediolateral"),
    "drift_ap": ("m/s²", "RMS des entfernten langsamen Anteils (Drift), anteroposterior"),
    "rms_3d": ("m/s²", "RMS des Betrags der 3D-Beschleunigung (nach Hochpass bzw. Entfernen des "
               "Trends, siehe highpass_hz, detrend)"),
    "rms_2d": ("m/s²", "RMS des Betrags der horizontalen Beschleunigung (ML und AP, nach Hochpass "
               "bzw. Entfernen des Trends)"),
    "rms_ml": ("m/s²", "RMS der mediolateralen Beschleunigung (nach Hochpass bzw. Entfernen des Trends)"),
    "rms_ap": ("m/s²", "RMS der anteroposterioren Beschleunigung (nach Hochpass bzw. Entfernen des "
               "Trends)"),
    "path_velocity_2d": ("m/s³", "Länge des horizontalen Beschleunigungspfads je Sekunde "
                         "(mittlere Geschwindigkeit)"),
    "path_velocity_3d": ("m/s³", "Länge des 3D-Beschleunigungspfads je Sekunde"),
    "jerk": ("m²/s⁶", "JERK: ½ ∫ (da_AP/dt)² + (da_ML/dt)² dt, bezogen auf die Dauer"),
    "jerk_magnitude": ("m²/s⁶", "Wie jerk, aus der Ableitung des Betrags der horizontalen "
                       "Beschleunigung"),
    "rms_hf_ml": ("m/s²", "RMS der ungefilterten mediolateralen Beschleunigung im oberen Band "
                  "(hf_band, Welch-Spektrum)"),
    "rms_hf_ap": ("m/s²", "RMS der ungefilterten anteroposterioren Beschleunigung im oberen Band"),
    "peak_freq_ml": ("Hz", "Frequenz des Maximums im oberen Band, mediolateral"),
    "peak_freq_ap": ("Hz", "Frequenz des Maximums im oberen Band, anteroposterior"),
    "error": ("", "Fehlermeldung, falls die Datei nicht ausgewertet werden konnte"),
    # Einstellungen
    "folder": ("", "Eingabeordner"),
    "pattern": ("", "Dateimuster der Aufnahmen"),
    "ignored_folders": ("", "Übersprungene Unterordner (dropOut immer)"),
    "name_sep": ("", "Trennzeichen zwischen Person und Bedingung"),
    "name_from": ("", "Verwendete Quelle des Namens (folder oder file)"),
    "name_from_auto": ("", "Quelle des Namens automatisch erkannt"),
    "window_s": ("s", "Länge des mittleren Analysefensters"),
    "lowpass_order": ("", "Ordnung des Tiefpasses (Butterworth, nullphasig)"),
    "highpass_hz": ("Hz", "Grenzfrequenz des Hochpasses gegen Gleichanteil und Drift (Butterworth, "
                    "nullphasig; leer = keiner)"),
    "highpass_order": ("", "Ordnung des Hochpasses"),
    "detrend": ("", "Im Fenster vor den RMS-Maßen entfernter Trend: mean, linear, quadratic oder leer "
                "(keiner)"),
    "hf_band": ("Hz", "Oberes Frequenzband für rms_hf_* und peak_freq_* (leer = nicht berechnet)"),
    "counter_col": ("", "Spalte mit dem Paketzähler"),
    "max_fraction": ("Anteil 0–1", "Schwelle Ausschlussvorschlag: Anteil ergänzter Proben"),
    "max_gap": ("s", "Schwelle Ausschlussvorschlag: längste Lücke"),
    "min_highpass_cycles": ("", "Schwelle Ausschlussvorschlag: Mindestzahl Schwingungen der "
                            "Hochpass-Grenzfrequenz je Aufnahme"),
    "require_complete": ("", "Ausschluss vorschlagen, wenn das Analysefenster unvollständig ist"),
    "axes": ("", "Sensorachsen für vertikal, mediolateral, anteroposterior"),
    "earth_up": ("", "Index der Hochachse im Erdsystem (0 = x, 1 = y, 2 = z)"),
    "gravity": ("m/s²", "Erdbeschleunigung (nur ohne freie Beschleunigung)"),
    "min_alignment": ("0–1", "Mindestausrichtung einer Sensorachse an der Körperachse"),
    "reader": ("", "Einlesefunktion (Datenformat) mit ihren Einstellungen"),
    "imubalancepy": ("", "Version des Programms"),
    "date": ("", "Datum der Auswertung"),
}

# Bereiche im Blatt SHEET_CONSTANT
_KIND_LABELS = {"Ergebnis": "Für alle Aufnahmen gleich", "Einstellung": "Einstellung der Auswertung",
                "Programm": "Programm"}


def sampling_rate(data, meta=None, time_col="time"):
    """Abtastrate aus den Kopfangaben (``OutputRate``, z. B. „60Hz“) oder der Zeitachse.

    Parameters
    ----------
    data : pandas.DataFrame
        Messwerte; ``time_col`` in s wird genutzt, wenn die Kopfangabe fehlt.
    meta : dict, optional
        Kopfangaben der Datei.
    time_col : str, optional
        Spalte mit der Zeit in s.

    Returns
    -------
    float
        Abtastrate in Hz.
    """
    rate = (meta or {}).get("OutputRate", "")
    match = re.search(r"[\d.]+", rate)
    if match:
        return float(match.group())
    return float(1 / np.median(np.diff(data[time_col])))


def orientation(data, quat_cols=QUAT_COLS, euler_cols=EULER_COLS):
    """Orientierung als Quaternion aus den Daten, sofern vorhanden.

    Parameters
    ----------
    data : pandas.DataFrame
        Messwerte.
    quat_cols : sequence of str, optional
        Quaternion (w, x, y, z), Sensor- → Erdsystem.
    euler_cols : sequence of str, optional
        Roll-, Nick-, Gierwinkel in Grad (Xsens-Konvention, siehe
        :func:`imubalancepy.preprocessing.euler_to_quat`); genutzt, wenn kein Quaternion
        vorliegt.

    Returns
    -------
    quat : numpy.ndarray, shape (n, 4) or None
        Quaternion oder ``None`` ohne Orientierungsdaten.
    source : str
        ``"quaternion"``, ``"euler"`` oder ``"none"``.
    """
    if set(quat_cols) <= set(data.columns):
        return data[list(quat_cols)].to_numpy(dtype=float), "quaternion"
    if set(euler_cols) <= set(data.columns):
        return euler_to_quat(data[list(euler_cols)].to_numpy(dtype=float)), "euler"
    return None, "none"


def body_acceleration(data, frame="horizontal", quat_cols=QUAT_COLS, euler_cols=EULER_COLS,
                      free_acc_cols=FREE_ACC_COLS, acc_cols=ACC_COLS, axes=("x", "y", "z"), earth_up=2,
                      gravity=GRAVITY, min_alignment=0.7):
    """Freie Beschleunigung im Körpersystem aus IMU-Messwerten.

    ``frame="horizontal"`` (Standard, mit Neigungskorrektur): Projektion der freien
    Beschleunigung im Erdsystem auf vertikal, ML und AP nach
    :func:`imubalancepy.preprocessing.to_horizontal_frame`. Erfordert Orientierungsdaten
    (Quaternion oder Euler-Winkel).

    ``frame="sensor"`` (ohne Neigungskorrektur): Achsen des
    Sensors mit Vorzeichen nach :func:`imubalancepy.preprocessing.body_axes`. Ohne
    Orientierungsdaten wird die Beschleunigung im Sensorsystem (mit Erdbeschleunigung)
    verwendet: Vorzeichen aus der Richtung der Erdbeschleunigung
    (:func:`imubalancepy.preprocessing.body_axes_from_gravity`), Erdbeschleunigung durch
    Abzug des Mittelwerts je Achse entfernt (Annahme: Sensorneigung während der Aufnahme
    konstant).

    Parameters
    ----------
    data : pandas.DataFrame
        Lückenlose Messwerte.
    frame : {"horizontal", "sensor"}, optional
        Bezugssystem der Körperachsen.
    quat_cols, euler_cols : sequence of str, optional
        Spalten der Orientierung, siehe :func:`orientation`.
    free_acc_cols : sequence of str, optional
        Freie Beschleunigung im Erdsystem (z. B. Xsens ``FreeAcc``); nur mit Orientierung.
    acc_cols : sequence of str, optional
        Beschleunigung im Sensorsystem einschließlich Erdbeschleunigung.
    axes, earth_up, min_alignment
        Siehe :func:`imubalancepy.preprocessing.body_axes`.
    gravity : float, optional
        Erdbeschleunigung in m/s² (nur bei ``acc_cols`` mit Orientierung).

    Returns
    -------
    acc_body : numpy.ndarray, shape (n, 3)
        Vertikal (+ oben), mediolateral (+ links), anteroposterior (+ hinten) in m/s².
    info : dict
        ``frame``, ``orientation`` (Quelle der Orientierung), ``vertical_alignment``
        (mittlere vertikale Komponente der vertikalen Sensorachse vor der Korrektur),
        ``sensor_tilt_deg`` (Neigung dieser Achse gegen die Lotrichtung) und
        ``heading_consistency`` (nur ``"horizontal"``, siehe
        :func:`imubalancepy.preprocessing.horizontal_frame`).
    """
    if frame not in ("horizontal", "sensor"):
        raise ValueError(f"Unbekanntes Bezugssystem {frame!r} (erlaubt: 'horizontal', 'sensor').")
    columns = set(data.columns)
    quat, source = orientation(data, quat_cols, euler_cols)
    info = {"frame": frame, "orientation": source, "heading_consistency": np.nan}

    if quat is None:
        if frame == "horizontal":
            raise ValueError("Neigungskorrektur (frame='horizontal') erfordert Orientierungsdaten "
                             "(Quaternion oder Euler-Winkel); ohne sie nur frame='sensor'.")
        if not set(acc_cols) <= columns:
            raise KeyError(f"Ohne Orientierung wird die Beschleunigung im Sensorsystem {acc_cols} benötigt.")
        acc = data[list(acc_cols)].to_numpy(dtype=float)
        index, signs, alignment = body_axes_from_gravity(acc, axes, min_alignment)
        acc_body = (acc - acc.mean(axis=0))[:, index] * signs
    else:
        if set(free_acc_cols) <= columns:
            acc_earth = data[list(free_acc_cols)].to_numpy(dtype=float)
        elif set(acc_cols) <= columns:
            acc_earth = free_acceleration(quat, data[list(acc_cols)].to_numpy(dtype=float), gravity)
        else:
            raise KeyError(f"Weder {free_acc_cols} noch {acc_cols} in den Daten.")
        index, signs, alignment = body_axes(quat, axes, earth_up, min_alignment)
        if frame == "horizontal":
            acc_body, info["heading_consistency"] = to_horizontal_frame(acc_earth, quat, axes, earth_up,
                                                                        min_alignment)
        else:
            acc_body = earth_to_sensor(quat, acc_earth)[:, index] * signs
    info["vertical_alignment"] = alignment
    info["sensor_tilt_deg"] = float(np.degrees(np.arccos(min(1.0, abs(alignment)))))
    return acc_body, info


def exclusion(fraction_interpolated, max_gap_s, window_complete, max_fraction=MAX_INTERPOLATED_FRACTION,
              max_gap=MAX_GAP_S, require_complete=False, duration_s=None, highpass_hz=None,
              min_highpass_cycles=MIN_HIGHPASS_CYCLES):
    """Vorschlag, ob eine Aufnahme wegen fehlender Daten auszuschließen ist.

    Die Aufnahme wird trotzdem ausgewertet; die Entscheidung bleibt bei der Analyse.
    Begründung der Standardschwellen siehe ``docs/dokumentation.qmd`` (Abschnitt
    Ausschlussvorschlag).

    Parameters
    ----------
    fraction_interpolated : float
        Anteil ergänzter Proben im Analysefenster.
    max_gap_s : float
        Längste Lücke im Analysefenster in s.
    window_complete : bool
        Ob das Analysefenster die volle Länge hat.
    max_fraction : float, optional
        Höchster zulässiger Anteil ergänzter Proben.
    max_gap : float, optional
        Längste zulässige Lücke in s.
    require_complete : bool, optional
        Unvollständiges Fenster (zu kurze Aufnahme) ebenfalls als Ausschlussgrund werten.
    duration_s : float or None, optional
        Dauer der ganzen Aufnahme in s (für die Prüfung des Hochpasses).
    highpass_hz : float or None, optional
        Grenzfrequenz des Hochpasses in Hz; ``None`` = nicht prüfen.
    min_highpass_cycles : float, optional
        Mindestzahl der Schwingungen der Grenzfrequenz in der Aufnahme,
        ``duration_s * highpass_hz`` (Standard 2). Bei kürzeren Aufnahmen reichen die
        Einschwingvorgänge des Hochpasses an den Rändern ins Fenster.

    Returns
    -------
    exclude : bool
        ``True``, wenn mindestens ein Kriterium verletzt ist.
    reason : str
        Verletzte Kriterien, durch „; “ getrennt (leer, wenn keines).
    """
    reasons = []
    if fraction_interpolated > max_fraction:
        reasons.append(f"ergänzte Proben {fraction_interpolated:.1%} > {max_fraction:.0%}".replace(".", ","))
    if max_gap_s > max_gap:
        reasons.append(f"Lücke {max_gap_s:.2f} s > {max_gap:.2f} s".replace(".", ","))
    if require_complete and not window_complete:
        reasons.append("Analysefenster unvollständig")
    if highpass_hz and duration_s is not None and duration_s * highpass_hz < min_highpass_cycles:
        reasons.append(f"Aufnahme {duration_s:.1f} s zu kurz für Hochpass {highpass_hz:g} Hz "
                       f"(< {min_highpass_cycles:g} Schwingungen)".replace(".", ","))
    return bool(reasons), "; ".join(reasons)


def analyze_data(data, fs, window_s=25.0, lowpass_hz=3.5, lowpass_order=5, counter_col="PacketCounter",
                 max_fraction=MAX_INTERPOLATED_FRACTION, max_gap=MAX_GAP_S, require_complete=False,
                 hf_band=HF_BAND, highpass_hz=0.1, highpass_order=2, detrend="mean",
                 min_highpass_cycles=MIN_HIGHPASS_CYCLES, **body_kwargs):
    """Kennwerte einer Aufnahme aus einem DataFrame (allgemein für IMUs).

    Ablauf: fehlende Pakete ergänzen, freie Beschleunigung im Körpersystem,
    Butterworth-Tief- und -Hochpass über die ganze Aufnahme (Standard 0,1–3,5 Hz),
    mittleres Fenster, Kennwerte; dazu der
    schnelle Anteil im oberen Band aus der ungefilterten Beschleunigung desselben Fensters.
    Jede Aufnahme wird ausgewertet; ein Ausschluss wird nur vorgeschlagen
    (``exclude_suggested``, siehe :func:`exclusion`).

    Parameters
    ----------
    data : pandas.DataFrame
        Messwerte (siehe :func:`body_acceleration`).
    fs : float
        Abtastrate in Hz.
    window_s : float or None, optional
        Länge des mittleren Analysefensters in s; ``None`` = ganz.
    lowpass_hz : float or None, optional
        Grenzfrequenz des Tiefpasses in Hz (Standard 3,5 Hz); ``None`` = ungefiltert.
    lowpass_order : int, optional
        Ordnung des Tiefpasses (Standard 5).
    counter_col : str or None, optional
        Paketzähler zum Ergänzen fehlender Pakete; ``None`` = nicht ergänzen.
    max_fraction, max_gap, require_complete, min_highpass_cycles
        Schwellen des Ausschlussvorschlags, siehe :func:`exclusion`.
    hf_band : tuple of float or None, optional
        Oberes Frequenzband in Hz für :func:`imubalancepy.balance.band_parameters`
        (Standard 4–9 Hz); ``None`` = nicht berechnen.
    highpass_hz : float or None, optional
        Grenzfrequenz des Hochpasses in Hz (Standard 0,1 Hz), der Gleichanteil und langsame
        Drift vor den Kennwerten entfernt, siehe :func:`imubalancepy.preprocessing.highpass`;
        ``None`` = kein Hochpass.
    highpass_order : int, optional
        Ordnung des Hochpasses (Standard 2).
    detrend : {"mean", "linear", "quadratic"} or None, optional
        Im Fenster vor den RMS-Maßen entfernter Trend (Standard nur Mittelwert), siehe
        :func:`imubalancepy.balance.remove_trend`. Für das Vorgehen von Moe-Nilssen &
        Helbostad (2002) ``highpass_hz=None, detrend="quadratic"``.
    **body_kwargs
        Weitere Argumente für :func:`body_acceleration` (z. B. ``frame``, ``axes``).

    Returns
    -------
    dict
        Angaben zum Bezugssystem (siehe :func:`body_acceleration`), Qualitätsangaben
        (``fs``, ``n_total``, ``n_interpolated``, ``max_gap_s``, ``n_interpolated_window``,
        ``fraction_interpolated_window``, ``max_gap_window_s``, ``window_complete``),
        Ausschlussvorschlag (``exclude_suggested``, ``exclude_reason``), die Kennwerte
        aus :func:`imubalancepy.balance.balance_parameters` und, wenn ``hf_band`` gesetzt
        ist, die aus :func:`imubalancepy.balance.band_parameters`. ``mean_ml``,
        ``mean_ap`` (Gleichanteil) und ``drift_ml``, ``drift_ap`` (RMS des insgesamt durch
        Hochpass und ``detrend`` entfernten langsamen Anteils um seinen Mittelwert) beziehen
        sich auf die nur tiefpassgefilterte Beschleunigung im Fenster.

    References
    ----------
    Moe-Nilssen, R., & Helbostad, J. L. (2002). Trunk accelerometry as a measure of balance
    control during quiet standing. Gait & Posture, 16(1), 60–68.
    https://doi.org/10.1016/S0966-6362(01)00200-4
    """
    if counter_col is not None and counter_col in data:
        data, interpolated = fill_missing_samples(data, counter_col)
    else:
        interpolated = np.zeros(len(data), dtype=bool)
    acc_body, info = body_acceleration(data, **body_kwargs)
    acc_filt = lowpass(acc_body, fs, lowpass_hz, lowpass_order)
    acc_sway = highpass(acc_filt, fs, highpass_hz, highpass_order)
    window = middle_window(len(acc_filt), fs, window_s)
    n_window = window.stop - window.start
    gaps_window = gap_summary(interpolated[window], fs)
    complete = window_s is None or n_window == int(np.floor(window_s * fs + 0.5))
    fraction = gaps_window["n_interpolated"] / n_window
    exclude, reason = exclusion(fraction, gaps_window["max_gap_s"], complete, max_fraction, max_gap,
                                require_complete, len(acc_filt) / fs, highpass_hz, min_highpass_cycles)
    result = {
        **info,
        "fs": fs,
        "lowpass_hz": lowpass_hz,
        "highpass_hz": highpass_hz,
        "n_total": len(acc_filt),
        **gap_summary(interpolated, fs),
        "n_interpolated_window": gaps_window["n_interpolated"],
        "fraction_interpolated_window": fraction,
        "max_gap_window_s": gaps_window["max_gap_s"],
        "window_complete": complete,
        "exclude_suggested": exclude,
        "exclude_reason": reason,
    }
    result["detrend"] = detrend
    result.update(balance_parameters(acc_sway[window], fs, detrend))
    # Gleichanteil und entfernter langsamer Anteil bezogen auf das nur tiefpassgefilterte Signal
    lowpassed = acc_filt[window]
    removed = lowpassed - remove_trend(acc_sway[window], detrend)[0]
    removed -= removed.mean(axis=0)
    drift = np.sqrt(np.mean(removed ** 2, axis=0))
    mean = lowpassed.mean(axis=0)
    result.update({"mean_ml": mean[1], "mean_ap": mean[2], "drift_ml": drift[1], "drift_ap": drift[2]})
    if hf_band is not None:
        result["hf_band"] = f"{hf_band[0]:g}–{hf_band[1]:g}"
        result.update(band_parameters(acc_body[window], fs, hf_band))
    return result


def analyze_recording(path, reader=read_dot_csv, **kwargs):
    """Kennwerte einer Aufnahmedatei.

    Parameters
    ----------
    path : str or Path
        Datei der Aufnahme.
    reader : callable, optional
        Funktion ``reader(path) -> (data, meta)``; Standard: Xsens-DOT-CSV.
    **kwargs
        Weitere Argumente für :func:`analyze_data`.

    Returns
    -------
    dict
        ``file`` und die Ergebnisse von :func:`analyze_data`.
    """
    data, meta = reader(path)
    return {"file": str(path), **analyze_data(data, sampling_rate(data, meta), **kwargs)}


def split_name(name, sep="_"):
    """Zerlegt den Namen einer Aufnahme in Person und Bedingung.

    Vorgabe: Der Name beginnt mit der Kennung der Person (z. B. ``VP1``), danach folgt
    nach dem ersten Trennzeichen die Bedingung (z. B. ``VP1_Boden`` → ``VP1``, ``Boden``).
    Weitere Trennzeichen gehören zur Bedingung. Die Bedingung wird nicht weiter gedeutet.

    Parameters
    ----------
    name : str
        Name der Aufnahme (siehe :func:`recording_name`).
    sep : str, optional
        Trennzeichen.

    Returns
    -------
    participant : str
        Kennung der Person (ganzer Name, wenn das Trennzeichen fehlt).
    condition : str or None
        Bedingung; ``None``, wenn das Trennzeichen fehlt oder nichts folgt.
    """
    participant, found, condition = name.partition(sep)
    return participant, (condition if found and condition else None)


def recording_name(path, folder, source="folder"):
    """Name einer Aufnahme aus dem Ordner- oder dem Dateinamen.

    Parameters
    ----------
    path, folder : Path
        Datei und Eingabeordner.
    source : {"folder", "file"}, optional
        ``"folder"``: Ordner der Datei (``VP1_Boden/Xsens DOT_….csv`` → ``VP1_Boden``);
        ``"file"``: Dateiname ohne Endung (``Messung/VP1_Boden.csv`` → ``VP1_Boden``). Liegt die
        Datei direkt in ``folder``, wird immer der Dateiname verwendet.

    Returns
    -------
    str
    """
    if source not in ("folder", "file"):
        raise ValueError(f"Unbekannte Namensquelle {source!r} (erlaubt: 'folder', 'file').")
    path = Path(path)
    if source == "file" or path.parent == Path(folder):
        return path.stem
    return path.parent.name


def detect_name_source(files, folder, sep="_"):
    """Erkennt, ob Person und Bedingung im Ordner- oder im Dateinamen stehen.

    Für beide Quellen wird gezählt, wie oft eine Bedingung bei mehreren Personen vorkommt
    (Summe der Personen je Bedingung, nur Bedingungen mit mindestens zwei Personen). Die
    Benennung nach dem Schema PN_Bedingung wiederholt Bedingungen über Personen hinweg;
    automatisch vergebene Namen (z. B. ``Xsens DOT_<Zeitstempel>``) tun das nicht. Gewählt
    wird die Quelle mit der höheren Zahl, bei Gleichstand der Ordnername.

    Parameters
    ----------
    files : sequence of Path
        Dateien (z. B. aus :func:`find_recordings`).
    folder : str or Path
        Eingabeordner.
    sep : str, optional
        Trennzeichen zwischen Person und Bedingung.

    Returns
    -------
    str
        ``"folder"`` oder ``"file"``.
    """
    def score(source):
        conditions = {}
        for path in files:
            participant, condition = split_name(recording_name(path, folder, source), sep)
            if condition is not None:
                conditions.setdefault(condition, set()).add(participant)
        return sum(len(people) for people in conditions.values() if len(people) > 1)

    return "file" if score("file") > score("folder") else "folder"


def find_recordings(folder, pattern="*.csv", exclude=(), ignore=IGNORED_FOLDERS):
    """Dateien eines Ordners (rekursiv) ohne ignorierte Unterordner.

    Unterordner, deren Name (ohne Rücksicht auf Groß-/Kleinschreibung) in ``ignore`` oder
    ``exclude`` steht, werden mit ihrem ganzen Inhalt übersprungen; standardmäßig immer
    ``dropOut`` (also auch ``dropout``, ``DropOut`` usw.) für verworfene Messungen.

    Parameters
    ----------
    folder : str or Path
        Eingabeordner.
    pattern : str, optional
        Dateimuster.
    exclude : sequence of str, optional
        Weitere zu überspringende Unterordner.
    ignore : sequence of str, optional
        Immer übersprungene Unterordner.

    Returns
    -------
    files : list of Path
        Auszuwertende Dateien, sortiert.
    ignored : list of Path
        Übersprungene Dateien.
    """
    folder = Path(folder)
    skip = {name.lower() for name in (*ignore, *exclude)}
    files, ignored = [], []
    for path in sorted(folder.rglob(pattern)):
        parts = path.relative_to(folder).parts[:-1]
        (ignored if any(part.lower() in skip for part in parts) else files).append(path)
    return files, ignored


def analyze_folder(folder, pattern="*.csv", exclude=(), out_dir=None, name_sep="_", name_from="auto", **kwargs):
    """Wertet alle Aufnahmen eines Ordners (rekursiv) aus.

    Ordner ``dropOut`` (beliebige Schreibweise) werden immer übersprungen, siehe
    :func:`find_recordings`. ``recording`` ist der Name der Aufnahme aus dem Ordner- oder
    Dateinamen (:func:`recording_name`; Quelle in ``name_source``), ``participant`` und
    ``condition`` sind dessen Teile vor und nach dem ersten ``name_sep``
    (:func:`split_name`), ``file`` der Pfad relativ zu ``folder``.

    Parameters
    ----------
    folder : str or Path
        Eingabeordner.
    pattern : str, optional
        Dateimuster.
    exclude : sequence of str, optional
        Weitere zu überspringende Unterordner.
    out_dir : str or Path, optional
        Ordner für die Ergebnistabelle ``balance_results.ods`` (:func:`write_results`);
        ``None`` = nicht speichern.
    name_sep : str, optional
        Trennzeichen zwischen Person und Bedingung.
    name_from : {"auto", "folder", "file"}, optional
        Quelle des Namens: automatisch erkannt (:func:`detect_name_source`), Ordner- oder
        Dateiname.
    **kwargs
        Weitere Argumente für :func:`analyze_recording`.

    Returns
    -------
    pandas.DataFrame
        Eine Zeile je Aufnahme; Fehler je Datei in der Spalte ``error``.
    """
    folder = Path(folder)
    files, _ = find_recordings(folder, pattern, exclude)
    name_from_auto = name_from == "auto"
    if name_from_auto:
        name_from = detect_name_source(files, folder, name_sep)
    rows = []
    for path in files:
        name = recording_name(path, folder, name_from)
        participant, condition = split_name(name, name_sep)
        row = {"recording": name, "participant": participant, "condition": condition,
               "name_source": name_from, "file": path.relative_to(folder).as_posix()}
        try:
            result = analyze_recording(path, **kwargs)
            result.pop("file")
            row.update(result)
        except Exception as err:  # Aufnahme protokollieren, Auswertung fortsetzen
            row["error"] = f"{type(err).__name__}: {err}"
        rows.append(row)
    results = pd.DataFrame(rows)
    if out_dir is not None:
        settings = {"folder": folder.as_posix(), "pattern": pattern,
                    "ignored_folders": [*IGNORED_FOLDERS, *exclude], "name_sep": name_sep,
                    "name_from": name_from, "name_from_auto": name_from_auto, **kwargs}
        write_results(results, Path(out_dir) / RESULTS_FILE, settings)
    return results


def split_constant(results, keep=ID_COLS):
    """Teilt die Ergebnisse in je Aufnahme veränderliche und für alle gleiche Spalten.

    Eine Spalte gilt als konstant, wenn sie in allen Zeilen denselben Wert hat (fehlende
    Werte zählen als Wert). Bei nur einer Aufnahme wird nicht geteilt.

    Parameters
    ----------
    results : pandas.DataFrame
        Ergebnisse je Aufnahme.
    keep : sequence of str, optional
        Spalten, die immer bei den Ergebnissen je Aufnahme bleiben (Kennung der Aufnahme).

    Returns
    -------
    data : pandas.DataFrame
        Veränderliche Spalten (eine Zeile je Aufnahme).
    constant : dict
        Konstante Spalten als ``{Spalte: Wert}``.
    """
    if len(results) < 2:
        return results, {}
    constant = [c for c in results.columns
                if c not in keep and results[c].nunique(dropna=False) == 1]
    values = {c: results[c].iloc[0] for c in constant}
    return results.drop(columns=constant), values


def _reader_name(reader):
    """Beschreibung einer Einlesefunktion als Text, z. B. ``read_imu_csv(fs=100)``.

    Parameters
    ----------
    reader : callable
        Funktion oder :func:`functools.partial`.

    Returns
    -------
    str
        Name der Funktion, bei ``partial`` mit den festgelegten Argumenten.
    """
    if isinstance(reader, functools.partial):
        args = [repr(a) for a in reader.args] + [f"{k}={v!r}" for k, v in reader.keywords.items()]
        return f"{_reader_name(reader.func)}({', '.join(args)})"
    return getattr(reader, "__name__", repr(reader))


def _cell(value):
    """Wert für eine Tabellenzelle (Folgen als Text, fehlende Werte leer)."""
    if callable(value):
        return _reader_name(value)
    if isinstance(value, (list, tuple)):
        return ", ".join(map(str, value))
    if isinstance(value, Path):
        return value.as_posix()
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return value.item() if isinstance(value, np.generic) else value


def write_results(results, path, settings=None):
    """Speichert die Ergebnisse als OpenDocument-Tabelle (``.ods``) mit drei Blättern.

    1. ``Einstellungen und Konstanten``: alle Spalten, die für alle Aufnahmen gleich sind
       (z. B. Abtastrate, Grenzfrequenz, Bezugssystem), die Einstellungen der Auswertung,
       die Version von imubalancepy und das Datum; je Zeile Bereich, Variable, Wert,
       Einheit und Erklärung.
    2. ``Ergebnisse je Aufnahme``: eine Zeile je Aufnahme mit allen Spalten, die sich
       zwischen den Aufnahmen unterscheiden (Kennung der Aufnahme immer).
    3. ``Erklärung der Variablen``: Einheit und Erklärung jeder Spalte aus Blatt 2.

    Parameters
    ----------
    results : pandas.DataFrame
        Ergebnisse je Aufnahme (:func:`analyze_folder`).
    path : str or Path
        Zieldatei (``.ods``); der Ordner wird bei Bedarf angelegt.
    settings : dict, optional
        Einstellungen der Auswertung (Name → Wert).

    Returns
    -------
    Path
        Geschriebene Datei.
    """
    from datetime import date
    from importlib.metadata import PackageNotFoundError, version

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data, constant = split_constant(results)
    try:
        package_version = version("imubalancepy")
    except PackageNotFoundError:
        package_version = ""
    rows = [("Ergebnis", k, v) for k, v in constant.items()]
    rows += [("Einstellung", k, v) for k, v in (settings or {}).items() if k not in constant]
    rows += [("Programm", "imubalancepy", package_version), ("Programm", "date", date.today().isoformat())]
    meta = pd.DataFrame([(_KIND_LABELS[kind], name, _cell(value), *VARIABLES.get(name, ("", "")))
                         for kind, name, value in rows],
                        columns=["Bereich", "Variable", "Wert", "Einheit", "Erklärung"])
    legend = pd.DataFrame([(name, *VARIABLES.get(name, ("", ""))) for name in data.columns],
                          columns=["Variable", "Einheit", "Erklärung"])
    with pd.ExcelWriter(path, engine="odf") as writer:
        meta.to_excel(writer, sheet_name=SHEET_CONSTANT, index=False)
        data.to_excel(writer, sheet_name=SHEET_DATA, index=False)
        legend.to_excel(writer, sheet_name=SHEET_VARIABLES, index=False)
    return path


def main(argv=None):
    """Kommandozeile: ``imubalancepy <ordner> [--out output] [--no-report]``."""
    from .report import create_report

    parser = argparse.ArgumentParser(description="Balancekennwerte aus IMU-Aufnahmen (L5) mit Report.")
    parser.add_argument("folder", help="Eingabeordner (rekursiv; Ordner dropOut werden immer übersprungen)")
    parser.add_argument("--out", default="output", help="Ausgabeordner (Standard: output)")
    parser.add_argument("--pattern", default="*.csv", help="Dateimuster (Standard: *.csv)")
    parser.add_argument("--exclude", nargs="*", default=[], help="weitere Unterordner überspringen")
    parser.add_argument("--sep", default="_", help="Trennzeichen zwischen Person und Bedingung (Standard: _)")
    parser.add_argument("--name-from", choices=("auto", "folder", "file"), default="auto",
                        help="PN_Bedingung im Ordner- oder Dateinamen (Standard: auto = erkennen)")
    parser.add_argument("--window", type=float, default=25.0, help="Analysefenster in s (Standard: 25)")
    parser.add_argument("--lowpass", type=float, default=3.5, help="Tiefpass in Hz (Standard: 3.5; 0 = keiner)")
    parser.add_argument("--lowpass-order", type=int, default=5, help="Ordnung des Tiefpasses (Standard: 5)")
    parser.add_argument("--highpass", type=float, default=0.1,
                        help="Hochpass in Hz gegen Gleichanteil und Drift (Standard: 0.1; 0 = keiner)")
    parser.add_argument("--highpass-order", type=int, default=2, help="Ordnung des Hochpasses (Standard: 2)")
    parser.add_argument("--detrend", choices=("mean", "linear", "quadratic", "none"), default="mean",
                        help="Trend im Fenster vor den RMS-Maßen entfernen (Standard: mean; quadratic "
                             "mit --highpass 0 wie Moe-Nilssen & Helbostad 2002; none = keinen)")
    parser.add_argument("--hf-band", type=float, nargs=2, default=list(HF_BAND), metavar=("UNTEN", "OBEN"),
                        help="oberes Frequenzband in Hz für rms_hf_*, peak_freq_* (Standard: 4 9)")
    parser.add_argument("--frame", choices=("horizontal", "sensor"), default="horizontal",
                        help="Körperachsen mit Neigungskorrektur (horizontal, Standard) oder Sensorachsen")
    parser.add_argument("--axes", default="xyz",
                        help="Sensorachsen vertikal, mediolateral, nach hinten (Standard: xyz)")
    parser.add_argument("--max-fraction", type=float, default=MAX_INTERPOLATED_FRACTION,
                        help=f"Ausschlussvorschlag: Anteil ergänzter Proben (Standard: {MAX_INTERPOLATED_FRACTION})")
    parser.add_argument("--max-gap", type=float, default=MAX_GAP_S,
                        help=f"Ausschlussvorschlag: längste Lücke in s (Standard: {MAX_GAP_S})")
    parser.add_argument("--format", choices=("dot", "csv"), default="dot",
                        help="Datenformat: dot = Xsens-DOT-Export (Standard), csv = allgemeine CSV-Datei")
    parser.add_argument("--fs", type=float, default=None,
                        help="nur --format csv: Abtastrate in Hz (sonst aus --time-col)")
    parser.add_argument("--columns", nargs="*", default=[], metavar="NAME=SPALTE",
                        help="nur --format csv: Spalten zuordnen, z. B. Quat_W=qw FreeAcc_X=ax")
    parser.add_argument("--time-col", default=None, help="nur --format csv: Spalte mit der Zeit")
    parser.add_argument("--time-unit", choices=tuple(TIME_UNITS), default="s",
                        help="nur --format csv: Einheit der Zeitspalte (Standard: s)")
    parser.add_argument("--csv-sep", default=",", help="nur --format csv: Spaltentrennzeichen (Standard: ,)")
    parser.add_argument("--decimal", default=".", help="nur --format csv: Dezimaltrennzeichen (Standard: .)")
    parser.add_argument("--skiprows", type=int, default=0,
                        help="nur --format csv: Zeilen vor der Kopfzeile (Standard: 0)")
    parser.add_argument("--no-report", action="store_true", help="keinen Report erzeugen")
    parser.add_argument("--quarto", default=None, help="Pfad zu Quarto (sonst automatisch gesucht)")
    args = parser.parse_args(argv)
    reader = read_dot_csv
    if args.format == "csv":
        bad = [c for c in args.columns if "=" not in c]
        if bad:
            parser.error(f"--columns erwartet NAME=SPALTE, nicht: {' '.join(bad)}")
        columns = dict(c.split("=", 1) for c in args.columns)
        if args.fs is None and args.time_col is None:
            parser.error("--format csv braucht --fs oder --time-col")
        reader = functools.partial(read_imu_csv, fs=args.fs, columns=columns, time_col=args.time_col,
                                   time_unit=args.time_unit, sep=args.csv_sep, decimal=args.decimal,
                                   skiprows=args.skiprows)
    results, files = create_report(args.folder, args.out, args.pattern, tuple(args.exclude), args.sep, args.name_from,
                                   window_s=args.window, lowpass_hz=args.lowpass or None,
                                   lowpass_order=args.lowpass_order, hf_band=tuple(args.hf_band),
                                   highpass_hz=args.highpass or None, highpass_order=args.highpass_order,
                                   detrend=None if args.detrend == "none" else args.detrend,
                                   frame=args.frame, axes=tuple(args.axes), max_fraction=args.max_fraction,
                                   max_gap=args.max_gap, render=not args.no_report, quarto=args.quarto,
                                   reader=reader)
    print(f"{len(results)} Aufnahmen ausgewertet -> {Path(args.out) / RESULTS_FILE}")
    if "exclude_suggested" in results:
        flagged = results[results["exclude_suggested"] == True]  # noqa: E712 (NaN bei Fehlern)
        print(f"Ausschluss vorgeschlagen: {len(flagged)}")
        if len(flagged):
            print(flagged[["file", "exclude_reason"]].to_string(index=False))
    if "error" in results:
        print(results.loc[results["error"].notna(), ["file", "error"]].to_string(index=False))
    if not args.no_report:
        print("Report: " + ", ".join(str(f) for f in files[1:]))
