"""Vorverarbeitung der IMU-Signale: Lücken füllen, freie Beschleunigung, Körperachsen, Filter,
Analysefenster."""
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import butter, filtfilt, sosfiltfilt
from scipy.spatial.transform import Rotation

GRAVITY = 9.80665  # m/s², Normfallbeschleunigung


def unwrap_counter(counter):
    """Linearisiert einen Paketzähler (Überläufe und fehlende Pakete).

    Ein negativer Sprung wird als Überlauf bei der nächsten Zweierpotenz gedeutet, die
    mindestens so groß ist wie der Sprung.

    Parameters
    ----------
    counter : array_like of int
        Paketzähler wie aufgezeichnet (z. B. ``PacketCounter``).

    Returns
    -------
    positions : numpy.ndarray of int
        Lückenhafte, streng monoton steigende Probenpositionen, beginnend bei 0.
    """
    counter = np.asarray(counter, dtype=np.int64)
    positions = np.zeros(len(counter), dtype=np.int64)
    for i in range(1, len(counter)):
        missing = counter[i] - counter[i - 1] - 1
        if missing < 0:
            power = 1
            while 2**power < abs(missing):
                power += 1
            missing = 2**power - 1 - counter[i - 1] + counter[i]
        positions[i] = positions[i - 1] + missing + 1
    return positions


def fill_missing_samples(data, counter_col="PacketCounter",
                         quat_cols=("Quat_W", "Quat_X", "Quat_Y", "Quat_Z")):
    """Ergänzt fehlende Pakete durch kubische Spline-Interpolation.

    Alle Messwertspalten werden über den linearisierten Paketzähler mit einem kubischen
    Spline (Randbedingung not-a-knot) auf ein lückenloses Raster interpoliert;
    Quaternionen werden danach wieder auf Länge 1 normiert. Über lange Lücken schwingt der
    Spline über; siehe den Ausschlussvorschlag in :func:`imubalancepy.pipeline.exclusion`.

    Parameters
    ----------
    data : pandas.DataFrame
        Messwerte mit Paketzähler, z. B. aus :func:`imubalancepy.read_dot_csv`.
    counter_col : str, optional
        Spalte mit dem Paketzähler.
    quat_cols : sequence of str, optional
        Spalten eines Quaternions (w, x, y, z), die nachnormiert werden; fehlen sie, wird
        nichts normiert.

    Returns
    -------
    filled : pandas.DataFrame
        Lückenlose Messwerte; ``counter_col`` enthält den linearisierten Zähler.
    interpolated : numpy.ndarray of bool
        ``True`` für ergänzte Proben.
    """
    positions = unwrap_counter(data[counter_col])
    n = positions[-1] + 1
    interpolated = np.ones(n, dtype=bool)
    interpolated[positions] = False
    if not interpolated.any():
        return data.reset_index(drop=True).copy(), interpolated
    grid = np.arange(n)
    filled = pd.DataFrame(index=grid)
    for col in data.columns:
        if col == counter_col:
            filled[col] = data[col].iloc[0] + grid
        else:
            filled[col] = CubicSpline(positions, data[col].to_numpy(dtype=float))(grid)
    quat_cols = [c for c in quat_cols if c in filled]
    if len(quat_cols) == 4:
        q = filled[quat_cols].to_numpy()
        filled[quat_cols] = q / np.linalg.norm(q, axis=1, keepdims=True)
    return filled, interpolated


def gap_summary(interpolated, fs):
    """Kennzahlen zu ergänzten Proben.

    Parameters
    ----------
    interpolated : array_like of bool
        Maske der ergänzten Proben aus :func:`fill_missing_samples`.
    fs : float
        Abtastrate in Hz.

    Returns
    -------
    dict
        ``n_interpolated`` (Anzahl ergänzter Proben) und ``max_gap_s`` (längste Lücke in s).
    """
    interpolated = np.asarray(interpolated, dtype=bool)
    longest = run = 0
    for value in interpolated:
        run = run + 1 if value else 0
        longest = max(longest, run)
    return {"n_interpolated": int(interpolated.sum()), "max_gap_s": longest / fs}


def quat_multiply(q1, q2):
    """Quaternionenprodukt ``q1 * q2`` (Hamilton-Konvention, Reihenfolge w, x, y, z).

    Vektorisiert über Zeilen.

    Parameters
    ----------
    q1, q2 : array_like, shape (n, 4) or (4,)
        Quaternionen.

    Returns
    -------
    numpy.ndarray, shape (n, 4) or (4,)
    """
    w1, x1, y1, z1 = np.moveaxis(np.asarray(q1, dtype=float), -1, 0)
    w2, x2, y2, z2 = np.moveaxis(np.asarray(q2, dtype=float), -1, 0)
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        x1 * w2 + w1 * x2 - z1 * y2 + y1 * z2,
        y1 * w2 + z1 * x2 + w1 * y2 - x1 * z2,
        z1 * w2 - y1 * x2 + x1 * y2 + w1 * z2,
    ], axis=-1)


def sensor_to_earth(quat, vectors):
    """Dreht Vektoren aus dem Sensor- ins Erdkoordinatensystem (``q * (0, v) * q⁻¹``).

    Parameters
    ----------
    quat : array_like, shape (n, 4)
        Orientierung (w, x, y, z), Sensor- → Erdkoordinatensystem.
    vectors : array_like, shape (n, 3)
        Vektoren im Sensorkoordinatensystem.

    Returns
    -------
    numpy.ndarray, shape (n, 3)
    """
    quat = np.asarray(quat, dtype=float)
    vectors = np.asarray(vectors, dtype=float)
    pure = np.concatenate([np.zeros(vectors.shape[:-1] + (1,)), vectors], axis=-1)
    conj = quat * np.array([1.0, -1.0, -1.0, -1.0])
    return quat_multiply(quat_multiply(quat, pure), conj)[..., 1:]


def earth_to_sensor(quat, vectors):
    """Dreht Vektoren aus dem Erd- ins Sensorkoordinatensystem (``q⁻¹ * (0, v) * q``).

    Parameters
    ----------
    quat : array_like, shape (n, 4)
        Orientierung (w, x, y, z), Sensor- → Erdkoordinatensystem.
    vectors : array_like, shape (n, 3)
        Vektoren im Erdkoordinatensystem.

    Returns
    -------
    numpy.ndarray, shape (n, 3)
    """
    conj = np.asarray(quat, dtype=float) * np.array([1.0, -1.0, -1.0, -1.0])
    return sensor_to_earth(conj, vectors)


def free_acceleration(quat, acc, gravity=GRAVITY):
    """Beschleunigung im Erdkoordinatensystem ohne Erdbeschleunigung.

    Drehung des Sensorvektors mit ``q * (0, a) * q⁻¹`` und Abzug der Erdbeschleunigung von der vertikalen Komponente. Nur für Rohdaten nötig;
    die Xsens DOT liefert diese Größe bereits als ``FreeAcc`` (Movella Inc., 2023,
    Abschnitt 4.2.4).

    Parameters
    ----------
    quat : array_like, shape (n, 4)
        Orientierung (w, x, y, z), Sensor- → Erdkoordinatensystem.
    acc : array_like, shape (n, 3)
        Beschleunigung im Sensorkoordinatensystem in m/s².
    gravity : float, optional
        Erdbeschleunigung in m/s².

    Returns
    -------
    numpy.ndarray, shape (n, 3)
        Freie Beschleunigung (x, y horizontal, z vertikal) in m/s².

    References
    ----------
    Movella Inc. (2023). *Xsens DOT user manual* (Document XD0502P, Revision I).
    https://www.movella.com/hubfs/Xsens%20DOT%20User%20Manual.pdf
    """
    rotated = sensor_to_earth(quat, acc)
    rotated[..., 2] -= gravity
    return rotated


def euler_to_quat(euler, degrees=True):
    """Quaternion aus Euler-Winkeln (Roll, Nick, Gier; Xsens-Konvention).

    Konvention der Xsens DOT: Gier-, Nick-, Rollwinkel als ZYX-Folge (Kardan- bzw.
    Luftfahrtfolge), Drehung Sensor- → Erdsystem (Movella Inc., 2023, Tabelle 10), also
    ``R = Rz(Gier) · Ry(Nick) · Rx(Roll)``.

    Parameters
    ----------
    euler : array_like, shape (n, 3)
        Roll-, Nick- und Gierwinkel (Drehung um x, y, z).
    degrees : bool, optional
        Winkel in Grad (Xsens) statt im Bogenmaß.

    Returns
    -------
    numpy.ndarray, shape (n, 4)
        Quaternion (w, x, y, z), Sensor- → Erdkoordinatensystem.

    References
    ----------
    Movella Inc. (2023). *Xsens DOT user manual* (Document XD0502P, Revision I).
    https://www.movella.com/hubfs/Xsens%20DOT%20User%20Manual.pdf
    """
    euler = np.atleast_2d(np.asarray(euler, dtype=float))
    xyzw = Rotation.from_euler("ZYX", euler[:, ::-1], degrees=degrees).as_quat()
    return np.concatenate([xyzw[:, 3:], xyzw[:, :3]], axis=1)


AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


def _axis_index(axes):
    index = [AXIS_INDEX[a] for a in axes]
    if sorted(index) != [0, 1, 2]:
        raise ValueError(f"Achsenzuordnung {axes} muss x, y und z je einmal enthalten.")
    return index


def _axis_signs(index, alignment, axes, min_alignment):
    """Vorzeichen der Sensorachsen aus der Ausrichtung der vertikalen Achse."""
    if abs(alignment) < min_alignment:
        raise ValueError(f"Sensorachse {axes[0]} ist nicht vertikal ausgerichtet "
                         f"(mittlere vertikale Komponente {alignment:+.2f}).")
    sign_vertical = 1.0 if alignment > 0 else -1.0
    # Parität der Zuordnung (Levi-Civita-Symbol): +1 für zyklische Reihenfolge
    parity = np.linalg.det(np.eye(3)[index])
    return np.array([sign_vertical, sign_vertical * parity, 1.0])


def body_axes(quat, axes=("x", "y", "z"), earth_up=2, min_alignment=0.7):
    """Zuordnung und Vorzeichen der Sensorachsen zu den Körperachsen.

    Körperachsen: vertikal (positiv nach oben), mediolateral (positiv nach links),
    anteroposterior (positiv nach hinten, vom Rücken weg).

    Die anteroposteriore Sensorachse zeigt durch die Befestigung am Rücken immer nach
    hinten. Ob die vertikale Sensorachse nach oben oder unten zeigt, wird aus der
    Orientierung bestimmt (mittlere vertikale Komponente der Achse im Erdsystem). Die
    Richtung der mediolateralen Achse folgt daraus, weil Sensor- und Körpersystem
    Rechtssysteme sind (vertikal × mediolateral = anteroposterior): Zeigt bei der
    Standardzuordnung x nach oben, zeigt y nach links, sonst nach rechts.

    Parameters
    ----------
    quat : array_like, shape (n, 4)
        Orientierung (w, x, y, z), Sensor- → Erdkoordinatensystem.
    axes : sequence of str, optional
        Sensorachsen (vertikal, mediolateral, anteroposterior), Standard ``("x", "y", "z")``.
    earth_up : int, optional
        Index der nach oben zeigenden Achse des Erdsystems (Xsens: 2 = z).
    min_alignment : float, optional
        Mindestbetrag der mittleren vertikalen Komponente der vertikalen Sensorachse
        (0,7 ≈ Neigung bis 45°); darunter ist die Zuordnung unsicher und es wird ein
        Fehler ausgelöst.

    Returns
    -------
    index : list of int
        Indizes der Sensorachsen für (vertikal, mediolateral, anteroposterior).
    signs : numpy.ndarray, shape (3,)
        Vorzeichen, mit denen die Sensorachsen multipliziert werden.
    alignment : float
        Mittlere vertikale Komponente der vertikalen Sensorachse vor der Korrektur
        (+1 = genau nach oben, −1 = genau nach unten).
    """
    index = _axis_index(axes)
    unit = np.zeros((len(quat), 3))
    unit[:, index[0]] = 1.0
    alignment = float(sensor_to_earth(quat, unit)[:, earth_up].mean())
    return index, _axis_signs(index, alignment, axes, min_alignment), alignment


def body_axes_from_gravity(acc_sensor, axes=("x", "y", "z"), min_alignment=0.7):
    """Wie :func:`body_axes`, aber ohne Orientierungsdaten aus der Erdbeschleunigung.

    Ein ruhender Beschleunigungsmesser misst die Gegenkraft zur Schwerkraft, also +g
    nach oben; die mittlere Beschleunigung im Sensorsystem zeigt daher im ruhigen Stand
    nach oben.

    Parameters
    ----------
    acc_sensor : array_like, shape (n, 3)
        Beschleunigung im Sensorsystem **einschließlich** Erdbeschleunigung.
    axes, min_alignment
        Siehe :func:`body_axes`.

    Returns
    -------
    index, signs, alignment
        Siehe :func:`body_axes`; ``alignment`` ist der Kosinus zwischen der vertikalen
        Sensorachse und der mittleren Beschleunigung.
    """
    index = _axis_index(axes)
    mean = np.asarray(acc_sensor, dtype=float).mean(axis=0)
    alignment = float(mean[index[0]] / np.linalg.norm(mean))
    return index, _axis_signs(index, alignment, axes, min_alignment), alignment


def to_body_frame(acc_sensor, quat, axes=("x", "y", "z"), earth_up=2, min_alignment=0.7):
    """Freie Beschleunigung in den Achsen des Sensors (ohne Neigungskorrektur).

    Parameters
    ----------
    acc_sensor : array_like, shape (n, 3)
        Freie Beschleunigung im Sensorkoordinatensystem in m/s².
    quat, axes, earth_up, min_alignment
        Siehe :func:`body_axes`.

    Returns
    -------
    acc_body : numpy.ndarray, shape (n, 3)
        Spalten vertikal (+ oben), mediolateral (+ links), anteroposterior (+ hinten).
    alignment : float
        Siehe :func:`body_axes`.

    Notes
    -----
    Die Achsen sind die des Sensors; eine Neigung des Sensors gegenüber der Vertikalen wird
    nicht korrigiert, ML und AP enthalten dann Anteile der vertikalen Beschleunigung.
    Moe-Nilssen (1998) und Moe-Nilssen und Helbostad (2002) transformieren deshalb in ein
    horizontal-vertikales System (siehe :func:`to_horizontal_frame`).

    References
    ----------
    Moe-Nilssen, R. (1998). A new method for evaluating motor control in gait under
    real-life environmental conditions. Part 1: The instrument. Clinical Biomechanics,
    13(4–5), 320–327. https://doi.org/10.1016/S0268-0033(98)00089-8

    Moe-Nilssen, R., & Helbostad, J. L. (2002). Trunk accelerometry as a measure of balance
    control during quiet standing. Gait & Posture, 16(1), 60–68.
    https://doi.org/10.1016/S0966-6362(01)00200-4
    """
    index, signs, alignment = body_axes(quat, axes, earth_up, min_alignment)
    return np.asarray(acc_sensor, dtype=float)[:, index] * signs, alignment


def horizontal_frame(quat, axes=("x", "y", "z"), earth_up=2, min_alignment=0.7):
    """Achsen des horizontal-vertikalen Körpersystems im Erdsystem.

    Vertikal ist die Lotrichtung des Erdsystems. Anteroposterior ist die mittlere
    horizontale Richtung der nach hinten zeigenden Sensorachse über die Aufnahme (feste
    Blickrichtung, wie die festen Achsen einer Kraftmessplatte); mediolateral steht
    senkrecht auf beiden (AP × vertikal = links). Damit entfällt die Annahme der
    konstanten Neigung, die die Korrektur aus der mittleren Beschleunigung nach
    Moe-Nilssen (1998) braucht: Die Orientierung wird für jede Probe berücksichtigt.

    Parameters
    ----------
    quat : array_like, shape (n, 4)
        Orientierung (w, x, y, z), Sensor- → Erdkoordinatensystem (Rechtssystem).
    axes : sequence of str, optional
        Sensorachsen (vertikal, mediolateral, anteroposterior); genutzt wird die
        anteroposteriore Achse, die nach hinten zeigen muss.
    earth_up : int, optional
        Index der nach oben zeigenden Achse des Erdsystems (Xsens: 2 = z).
    min_alignment : float, optional
        Mindestlänge der gemittelten horizontalen Projektion der AP-Achse; kürzer heißt
        stark geneigter Sensor oder wechselnde Blickrichtung → Fehler.

    Returns
    -------
    frame : numpy.ndarray, shape (3, 3)
        Zeilen: Einheitsvektoren vertikal, mediolateral, anteroposterior im Erdsystem.
    heading_consistency : float
        Länge der gemittelten horizontalen Projektion (1 = gleichbleibende Richtung,
        Sensor-AP-Achse waagerecht).

    References
    ----------
    Moe-Nilssen, R. (1998). A new method for evaluating motor control in gait under
    real-life environmental conditions. Part 1: The instrument. Clinical Biomechanics,
    13(4–5), 320–327. https://doi.org/10.1016/S0268-0033(98)00089-8
    """
    index = _axis_index(axes)
    unit = np.zeros((len(quat), 3))
    unit[:, index[2]] = 1.0
    ap_earth = sensor_to_earth(quat, unit)
    up = np.eye(3)[earth_up]
    horizontal = ap_earth - np.outer(ap_earth @ up, up)
    mean = horizontal.mean(axis=0)
    consistency = float(np.linalg.norm(mean))
    if consistency < min_alignment:
        raise ValueError(f"Richtung der Sensorachse {axes[2]} ist nicht eindeutig horizontal "
                         f"(Länge der mittleren Projektion {consistency:.2f}).")
    ap = mean / consistency
    return np.vstack([up, np.cross(ap, up), ap]), consistency


def to_horizontal_frame(acc_earth, quat, axes=("x", "y", "z"), earth_up=2, min_alignment=0.7):
    """Freie Beschleunigung im horizontal-vertikalen Körpersystem (mit Neigungskorrektur).

    Die freie Beschleunigung im Erdsystem wird auf die Achsen aus
    :func:`horizontal_frame` projiziert. Die Neigung des Sensors gegenüber der Lotrichtung
    geht damit nicht in ML und AP ein; Moe-Nilssen und Helbostad (2002) empfehlen diese
    Korrektur für die Rumpfbeschleunigung im ruhigen Stand ausdrücklich.

    Parameters
    ----------
    acc_earth : array_like, shape (n, 3)
        Freie Beschleunigung im Erdsystem in m/s².
    quat, axes, earth_up, min_alignment
        Siehe :func:`horizontal_frame`.

    Returns
    -------
    acc_body : numpy.ndarray, shape (n, 3)
        Spalten vertikal (+ oben), mediolateral (+ links), anteroposterior (+ hinten).
    heading_consistency : float
        Siehe :func:`horizontal_frame`.

    References
    ----------
    Moe-Nilssen, R. (1998). A new method for evaluating motor control in gait under
    real-life environmental conditions. Part 1: The instrument. Clinical Biomechanics,
    13(4–5), 320–327. https://doi.org/10.1016/S0268-0033(98)00089-8

    Moe-Nilssen, R., & Helbostad, J. L. (2002). Trunk accelerometry as a measure of balance
    control during quiet standing. Gait & Posture, 16(1), 60–68.
    https://doi.org/10.1016/S0966-6362(01)00200-4
    """
    # Moe-Nilssen, R. (1998). A new method for evaluating motor control in gait under real-life
    # environmental conditions. Part 1: The instrument. Clinical Biomechanics, 13(4–5), 320–327.
    # https://doi.org/10.1016/S0268-0033(98)00089-8
    frame, consistency = horizontal_frame(quat, axes, earth_up, min_alignment)
    return np.asarray(acc_earth, dtype=float) @ frame.T, consistency


def lowpass(x, fs, cutoff=3.5, order=5):
    """Nullphasiger Butterworth-Tiefpass (vorwärts und rückwärts gefiltert).

    Parameters
    ----------
    x : array_like, shape (n,) or (n, k)
        Signal(e) entlang der ersten Achse.
    fs : float
        Abtastrate in Hz.
    cutoff : float or None, optional
        Grenzfrequenz in Hz (Standard 3,5 Hz wie Mancini et al., 2011, 2012); ``None`` =
        nicht filtern.
    order : int, optional
        Filterordnung.

    Returns
    -------
    numpy.ndarray
        Gefiltertes Signal.

    Notes
    -----
    Randbehandlung: ungerade Spiegelung mit ``padlen = 3 * order``.

    References
    ----------
    Mancini, M., Salarian, A., Carlson-Kuhta, P., Zampieri, C., King, L., Chiari, L., &
    Horak, F. B. (2012). ISway: A sensitive, valid and reliable measure of postural
    control. Journal of NeuroEngineering and Rehabilitation, 9, 59.
    https://doi.org/10.1186/1743-0003-9-59
    """
    x = np.asarray(x, dtype=float)
    if cutoff is None:
        return x.copy()
    if not 0 < cutoff < fs / 2:
        raise ValueError(f"Grenzfrequenz {cutoff} Hz muss zwischen 0 und fs/2 = {fs / 2} Hz liegen.")
    b, a = butter(order, cutoff / (fs / 2), btype="low")
    return filtfilt(b, a, x, axis=0, padtype="odd", padlen=3 * order)



def highpass(x, fs, cutoff=0.1, order=2):
    """Nullphasiger Butterworth-Hochpass (vorwärts und rückwärts gefiltert).

    Entfernt Gleichanteil und langsame Drift vor den Schwankungsmaßen. Zusammen mit
    :func:`lowpass` ergibt sich ein Bandpass (Standard 0,1–3,5 Hz).

    Parameters
    ----------
    x : array_like, shape (n,) or (n, k)
        Signal(e) entlang der ersten Achse.
    fs : float
        Abtastrate in Hz.
    cutoff : float or None, optional
        Grenzfrequenz in Hz (Standard 0,1 Hz); ``None`` = nicht filtern.
    order : int, optional
        Filterordnung (Standard 2; durch das Vorwärts-/Rückwärtsfiltern wirkt sie doppelt,
        Dämpfung bei der Grenzfrequenz 6 dB).

    Returns
    -------
    numpy.ndarray
        Gefiltertes Signal.

    Notes
    -----
    Gefiltert wird in Second-Order-Sections (numerisch stabil bei sehr niedriger
    Grenzfrequenz) mit der Randbehandlung von :func:`scipy.signal.sosfiltfilt` (ungerade
    Spiegelung). Die Grenzfrequenz muss deutlich über dem Kehrwert der Aufnahmedauer liegen
    (bei 30 s also deutlich über 0,03 Hz): Sonst passt keine ganze Schwingung in die
    Aufnahme, und die Einschwingvorgänge an den Rändern verfälschen das Analysefenster.
    Filtern über die ganze Aufnahme vor dem Ausschneiden des Fensters hält sie vom Fenster
    fern. Die Grenze von 0,1 Hz ist eine eigene, an den Daten geprüfte Festlegung (siehe
    Dokumentation); dass Gleichanteil und langsame Drift vor Maßen im Zeitbereich entfernt
    werden sollten, empfehlen Moe-Nilssen & Helbostad (2002).

    References
    ----------
    Moe-Nilssen, R., & Helbostad, J. L. (2002). Trunk accelerometry as a measure of balance
    control during quiet standing. Gait & Posture, 16(1), 60–68.
    https://doi.org/10.1016/S0966-6362(01)00200-4
    """
    x = np.asarray(x, dtype=float)
    if cutoff is None:
        return x.copy()
    if not 0 < cutoff < fs / 2:
        raise ValueError(f"Grenzfrequenz {cutoff} Hz muss zwischen 0 und fs/2 = {fs / 2} Hz liegen.")
    sos = butter(order, cutoff / (fs / 2), btype="high", output="sos")
    return sosfiltfilt(sos, x, axis=0, padtype="odd")

def middle_window(n, fs, duration=25.0):
    """Indexbereich der mittleren ``duration`` Sekunden einer Aufnahme.

    Das Fenster liegt mittig; halbe Proben werden von null weg gerundet.

    Parameters
    ----------
    n : int
        Anzahl der Proben.
    fs : float
        Abtastrate in Hz.
    duration : float or None, optional
        Länge des Fensters in s; ``None`` = ganze Aufnahme.

    Returns
    -------
    slice
        Bereich der Proben (0-basiert). Ist die Aufnahme zu kurz, die ganze Aufnahme.
    """
    if duration is None:
        return slice(0, n)
    n_window = int(np.floor(duration * fs + 0.5))
    if n <= n_window + 1:
        return slice(0, n)
    start = int(np.floor(n / 2 + 0.5)) - int(np.floor(n_window / 2 + 0.5)) - 1
    return slice(start, start + n_window)
