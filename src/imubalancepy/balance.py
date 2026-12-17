"""Kennwerte der Körperschwankung aus der Beschleunigung eines Sensors in Höhe L5.

Ein Sensor am Rücken in Höhe L5 liegt nahe am Körperschwerpunkt (COM); seine horizontale
Beschleunigung bildet die Beschleunigung des COM ab. Nach dem Modell des invertierten
Pendels ist diese proportional zum Abstand zwischen Druckmittelpunkt (COP) und COM, also
zu der Größe, die die Kraftmessplatte erfasst (Geursen et al., 1976; Winter, 1995); die
horizontale Bodenreaktionskraft ist Masse mal Beschleunigung des Schwerpunkts (Breniere & Do,
1986). Beschleunigungsbasierte
Schwankungsmaße korrelieren entsprechend mit den gleichen Maßen der Kraftmessplatte
(Mancini et al., 2011, 2012; Mayagoitia et al., 2002; Neville et al., 2015; Whitney et al.,
2011) und unterscheiden Bedingungen ähnlich wie diese (Mayagoitia et al., 2002;
Moe-Nilssen & Helbostad, 2002).
"""
# Breniere, Y., & Do, M. C. (1986). When and how does steady state gait movement induced from
# upright posture begin? Journal of Biomechanics, 19(12), 1035–1040.
# https://doi.org/10.1016/0021-9290(86)90120-X
#
# Geursen, J.-B., Altena, D., Massen, C.-H., & Verduin, M. (1976). A model of the standing man for
# the description of his dynamic behaviour. Agressologie, 17(B), 63–69.
#
# Mancini, M., Horak, F. B., Zampieri, C., Carlson-Kuhta, P., Nutt, J. G., & Chiari, L. (2011).
# Trunk accelerometry reveals postural instability in untreated Parkinson's disease. Parkinsonism
# & Related Disorders, 17(7), 557–562. https://doi.org/10.1016/j.parkreldis.2011.05.010
#
# Mancini, M., Salarian, A., Carlson-Kuhta, P., Zampieri, C., King, L., Chiari, L., & Horak, F. B.
# (2012). ISway: A sensitive, valid and reliable measure of postural control. Journal of
# NeuroEngineering and Rehabilitation, 9, 59. https://doi.org/10.1186/1743-0003-9-59
#
# Mayagoitia, R. E., Lötters, J. C., Veltink, P. H., & Hermens, H. (2002). Standing balance
# evaluation using a triaxial accelerometer. Gait & Posture, 16(1), 55–59.
# https://doi.org/10.1016/S0966-6362(01)00199-0
#
# Moe-Nilssen, R., & Helbostad, J. L. (2002). Trunk accelerometry as a measure of balance control
# during quiet standing. Gait & Posture, 16(1), 60–68.
# https://doi.org/10.1016/S0966-6362(01)00200-4
#
# Neville, C., Ludlow, C., & Rieger, B. (2015). Measuring postural stability with an inertial
# sensor: Validity and sensitivity. Medical Devices: Evidence and Research, 8, 447–455.
# https://doi.org/10.2147/MDER.S91719
#
# Prieto, T. E., Myklebust, J. B., Hoffmann, R. G., Lovett, E. G., & Myklebust, B. M. (1996).
# Measures of postural steadiness: Differences between healthy young and elderly adults. IEEE
# Transactions on Biomedical Engineering, 43(9), 956–966. https://doi.org/10.1109/10.532130
#
# Whitney, S. L., Roche, J. L., Marchetti, G. F., Lin, C.-C., Steed, D. P., Furman, G. R.,
# Musolino, M. C., & Redfern, M. S. (2011). A comparison of accelerometry and center of pressure
# measures during computerized dynamic posturography: A measure of balance. Gait & Posture, 33(4),
# 594–599. https://doi.org/10.1016/j.gaitpost.2011.01.015
#
# Winter, D. A. (1995). Human balance and posture control during standing and walking. Gait &
# Posture, 3(4), 193–214. https://doi.org/10.1016/0966-6362(96)82849-9
import numpy as np


DETREND_ORDERS = {"quadratic": 2, "linear": 1, "mean": 0}


def remove_trend(x, detrend="mean"):
    """Entfernt Mittelwert oder langsamen Trend je Spalte (Polynom über das ganze Fenster).

    Parameters
    ----------
    x : array_like, shape (n,) or (n, k)
        Signal(e) entlang der ersten Achse.
    detrend : {"quadratic", "linear", "mean"} or None, optional
        Grad des Trends: nur Mittelwert (Standard), linear, quadratisch (wie Moe-Nilssen &
        Helbostad, 2002); ``None`` = nichts entfernen.

    Returns
    -------
    residual : numpy.ndarray
        Signal ohne Trend.
    trend : numpy.ndarray
        Entfernter Trend (Nullen bei ``None``).

    Notes
    -----
    Moe-Nilssen & Helbostad (2002) entfernten bei der Rumpfbeschleunigung im ruhigen Stand
    nach der Neigungskorrektur die Drift durch langsame Schwankung über einen quadratischen
    Trend; über 30 s entspricht das nach ihrer Angabe einem Hochpass von 0,016 Hz.
    ``detrend="quadratic"`` (ohne Hochpass, ``highpass_hz=None`` in
    :func:`imubalancepy.pipeline.analyze_data`) bildet dieses Vorgehen nach. Was ein
    Polynom entfernt, hängt aber von der Fensterlänge ab, und Grenzfrequenz und Dämpfung
    lassen sich nicht angeben; die Pipeline entfernt die Drift daher standardmäßig mit
    einem Hochpass (:func:`imubalancepy.preprocessing.highpass`).

    References
    ----------
    Moe-Nilssen, R., & Helbostad, J. L. (2002). Trunk accelerometry as a measure of balance
    control during quiet standing. Gait & Posture, 16(1), 60–68.
    https://doi.org/10.1016/S0966-6362(01)00200-4
    """
    x = np.asarray(x, dtype=float)
    if detrend is None:
        return x.copy(), np.zeros_like(x)
    if detrend not in DETREND_ORDERS:
        raise ValueError(f"detrend muss {list(DETREND_ORDERS)} oder None sein, nicht {detrend!r}.")
    t = np.linspace(-1.0, 1.0, len(x))
    coef = np.polynomial.polynomial.polyfit(t, x, DETREND_ORDERS[detrend])
    trend = np.polynomial.polynomial.polyval(t, coef).T
    trend = trend.reshape(x.shape)
    return x - trend, trend


def balance_parameters(acc, fs, detrend="mean"):
    """Schwankungsmaße aus der freien Beschleunigung eines Analysefensters.

    Parameters
    ----------
    acc : array_like, shape (n, 3)
        Gefilterte freie Beschleunigung im Körpersystem in m/s², Spalten vertikal
        (+ oben), mediolateral (+ links), anteroposterior (+ hinten), z. B. aus
        :func:`imubalancepy.preprocessing.to_body_frame`.
    fs : float
        Abtastrate in Hz.
    detrend : {"quadratic", "linear", "mean"} or None, optional
        Mittelwert bzw. langsamen Trend je Achse vor den RMS-Maßen und ``jerk_magnitude``
        entfernen (Standard: nur Mittelwert, siehe :func:`remove_trend`); ``None`` = nichts
        entfernen.
        Pfad und JERK werden aus der Beschleunigung selbst berechnet.

    Returns
    -------
    dict
        ``n_samples``
            Anzahl der Proben im Fenster.
        ``mean_ml``, ``mean_ap``
            Mittelwert der mediolateralen bzw. anteroposterioren Beschleunigung im Fenster
            in m/s² (Gleichanteil; bei richtiger Orientierung nahe null).
        ``drift_ml``, ``drift_ap``
            RMS des entfernten Trends um seinen Mittelwert in m/s² (langsame Drift; 0 bei
            ``detrend="mean"`` oder ``None``).
        ``duration_s``
            Dauer ``(n - 1) / fs`` in s.
        ``rms_3d``
            RMS des Betrags der 3D-Beschleunigung in m/s², nach Entfernen des Trends
            (ebenso die übrigen RMS-Maße).
        ``rms_2d``
            RMS des Betrags der horizontalen (ML/AP) Beschleunigung in m/s².
        ``rms_ml``, ``rms_ap``
            RMS der mediolateralen bzw. anteroposterioren Beschleunigung in m/s².
        ``path_velocity_2d``
            Länge des horizontalen Beschleunigungspfads je Sekunde in m/s³
            („normalized path length“ nach Whitney et al., 2011).
        ``path_velocity_3d``
            Länge des 3D-Beschleunigungspfads je Sekunde in m/s³.
        ``jerk``
            JERK nach Mancini et al. (2011, 2012), ½ ∫ (da_AP/dt)² + (da_ML/dt)² dt, auf die
            Dauer bezogen, in m²/s⁶.
        ``jerk_magnitude``
            Wie ``jerk``, aber aus der Ableitung des Betrags der horizontalen Beschleunigung
            (nach Entfernen des Trends, da der Betrag vom Gleichanteil abhängt), in m²/s⁶.

    Notes
    -----
    Die Maße werden im Körpersystem berechnet (ML/AP statt der beliebig ausgerichteten
    horizontalen Achsen des Erdsystems). Mit Neigungskorrektur
    (Standard der Pipeline, empfohlen von Moe-Nilssen & Helbostad, 2002) liegen ML und AP
    in der wahren Horizontalen; ohne sie enthalten sie bei geneigtem Sensor Anteile der
    vertikalen Beschleunigung.

    RMS und mittlere Geschwindigkeit übertragen die COP-Maße „rms distance“ und „mean
    velocity“ nach Prieto et al. (1996) auf die Beschleunigung. Wie die „rms distance“, die
    vom mittleren COP aus gemessen wird, beziehen sich die RMS-Maße nicht auf null: Die freie
    Beschleunigung sollte um null schwanken, enthält aber bei einem kleinen Fehler der
    geschätzten Lotrichtung einen Gleichanteil (etwa g · sin φ, bei 0,5° rund 0,09 m/s²) und
    durch langsame Schwankung eine Drift der Neigung. Beides sollte vor den RMS-Maßen
    entfernt werden, wie von Moe-Nilssen & Helbostad (2002) empfohlen („corrected for tilt …
    and drift associated with low frequency body sway“). Die Pipeline entfernt die Drift
    mit einem Hochpass (Standard 0,1 Hz) vor dem Fenster; hier wird dann nur noch der
    Mittelwert abgezogen. Alternativ entfernt ``detrend="quadratic"`` die Drift wie bei
    Moe-Nilssen & Helbostad (2002) als quadratischen Trend.
    RMS, Pfadlänge bzw. mittlere Geschwindigkeit und JERK sind die von Mancini et al. (2012)
    für die Beschleunigung in Höhe L5 empfohlenen Maße; der RMS der Beschleunigung in Höhe
    L5 korreliert mit dem der Kraftmessplatte (Neville et al., 2015). Die Ableitungen werden
    als Differenzenquotient ``diff * fs`` gebildet und mit der Trapezregel integriert; der
    Bezug auf die Dauer macht Aufnahmen unterschiedlicher Länge vergleichbar.

    References
    ----------
    Mancini, M., Horak, F. B., Zampieri, C., Carlson-Kuhta, P., Nutt, J. G., & Chiari, L.
    (2011). Trunk accelerometry reveals postural instability in untreated Parkinson's
    disease. Parkinsonism & Related Disorders, 17(7), 557–562.
    https://doi.org/10.1016/j.parkreldis.2011.05.010

    Mancini, M., Salarian, A., Carlson-Kuhta, P., Zampieri, C., King, L., Chiari, L., &
    Horak, F. B. (2012). ISway: A sensitive, valid and reliable measure of postural
    control. Journal of NeuroEngineering and Rehabilitation, 9, 59.
    https://doi.org/10.1186/1743-0003-9-59

    Moe-Nilssen, R., & Helbostad, J. L. (2002). Trunk accelerometry as a measure of balance
    control during quiet standing. Gait & Posture, 16(1), 60–68.
    https://doi.org/10.1016/S0966-6362(01)00200-4

    Neville, C., Ludlow, C., & Rieger, B. (2015). Measuring postural stability with an
    inertial sensor: Validity and sensitivity. Medical Devices: Evidence and Research, 8,
    447–455. https://doi.org/10.2147/MDER.S91719

    Prieto, T. E., Myklebust, J. B., Hoffmann, R. G., Lovett, E. G., & Myklebust, B. M.
    (1996). Measures of postural steadiness: Differences between healthy young and elderly
    adults. IEEE Transactions on Biomedical Engineering, 43(9), 956–966.
    https://doi.org/10.1109/10.532130

    Whitney, S. L., Roche, J. L., Marchetti, G. F., Lin, C.-C., Steed, D. P., Furman, G. R.,
    Musolino, M. C., & Redfern, M. S. (2011). A comparison of accelerometry and center of
    pressure measures during computerized dynamic posturography: A measure of balance. Gait
    & Posture, 33(4), 594–599. https://doi.org/10.1016/j.gaitpost.2011.01.015
    """
    acc = np.asarray(acc, dtype=float)
    n = len(acc)
    if n < 3:
        raise ValueError("Mindestens drei Proben erforderlich.")
    duration = (n - 1) / fs
    mean = acc.mean(axis=0)
    centered, trend = remove_trend(acc, detrend)
    drift = np.sqrt(np.mean((trend - trend.mean(axis=0)) ** 2, axis=0))
    horizontal = acc[:, 1:]
    norm_2d_c = np.linalg.norm(centered[:, 1:], axis=1)
    norm_3d_c = np.linalg.norm(centered, axis=1)

    jerk_xy = np.diff(horizontal, axis=0) * fs
    jerk_norm = np.diff(norm_2d_c) * fs
    dt = 1 / fs
    return {
        "n_samples": n,
        "duration_s": duration,
        "mean_ml": float(mean[1]),
        "mean_ap": float(mean[2]),
        "drift_ml": float(drift[1]),
        "drift_ap": float(drift[2]),
        "rms_3d": float(np.sqrt(np.mean(norm_3d_c**2))),
        "rms_2d": float(np.sqrt(np.mean(norm_2d_c**2))),
        "rms_ml": float(np.sqrt(np.mean(centered[:, 1]**2))),
        "rms_ap": float(np.sqrt(np.mean(centered[:, 2]**2))),
        "path_velocity_2d": float(np.linalg.norm(np.diff(horizontal, axis=0), axis=1).sum() / duration),
        "path_velocity_3d": float(np.linalg.norm(np.diff(acc, axis=0), axis=1).sum() / duration),
        "jerk": float(0.5 * np.trapezoid((jerk_xy**2).sum(axis=1), dx=dt) / duration),
        "jerk_magnitude": float(0.5 * np.trapezoid(jerk_norm**2, dx=dt) / duration),
    }


def band_parameters(acc, fs, band=(4.0, 9.0), nperseg=256):
    """Anteil der horizontalen Beschleunigung in einem oberen Frequenzband.

    Ergänzt :func:`balance_parameters` um den schnellen Anteil, den der Tiefpass der
    Schwankungsmaße entfernt. Die Funktion erwartet daher die *ungefilterte* freie
    Beschleunigung eines Analysefensters.

    Parameters
    ----------
    acc : array_like, shape (n, 3)
        Ungefilterte freie Beschleunigung im Körpersystem in m/s², Spalten vertikal,
        mediolateral, anteroposterior.
    fs : float
        Abtastrate in Hz.
    band : tuple of float, optional
        Untere und obere Grenze des Bands in Hz (Standard 4–9 Hz).
    nperseg : int, optional
        Segmentlänge des Welch-Spektrums in Proben (Standard 256, bei 60 Hz etwa 4,3 s und
        eine Auflösung von 0,23 Hz); bei kürzeren Fenstern die Fensterlänge.

    Returns
    -------
    dict
        ``rms_hf_ml``, ``rms_hf_ap``
            RMS der mediolateralen bzw. anteroposterioren Beschleunigung im Band in m/s²
            (Wurzel der Leistung des Spektrums im Band).
        ``peak_freq_ml``, ``peak_freq_ap``
            Frequenz des Maximums des Spektrums im Band in Hz.

    Notes
    -----
    Leistungsdichtespektrum nach Welch (Hann-Fenster, 50 % Überlappung) je Richtung nach
    Abzug des Mittelwerts; die Leistung im Band wird mit der Rechteckregel summiert.

    Das Standardband umfasst das Maximum bei etwa 5–7 Hz, das in Aufnahmen auf einem
    Balance-Kreisel mit der Xsens DOT an L5 vor allem mediolateral auftrat (siehe
    Dokumentation, Abschnitt Tiefpass). Es liegt oberhalb der Grenzfrequenz des Tiefpasses
    (3,5 Hz), sodass sich beide Anteile nicht überschneiden. Die Bandgrenzen beruhen auf
    diesen Daten, nicht auf Literatur.
    """
    from scipy.signal import welch

    acc = np.asarray(acc, dtype=float)
    low, high = band
    if not 0 <= low < high <= fs / 2:
        raise ValueError(f"Band {band} Hz muss zwischen 0 und fs/2 = {fs / 2} Hz liegen.")
    horizontal = acc[:, 1:] - acc[:, 1:].mean(axis=0)
    freqs, power = welch(horizontal, fs, nperseg=min(nperseg, len(acc)), axis=0)
    inside = (freqs >= low) & (freqs <= high)
    if not inside.any():
        raise ValueError(f"Band {band} Hz enthält bei dieser Fensterlänge keine Frequenz des Spektrums.")
    df = freqs[1] - freqs[0]
    rms = np.sqrt(power[inside].sum(axis=0) * df)
    peak = freqs[inside][np.argmax(power[inside], axis=0)]
    return {"rms_hf_ml": float(rms[0]), "rms_hf_ap": float(rms[1]),
            "peak_freq_ml": float(peak[0]), "peak_freq_ap": float(peak[1])}
