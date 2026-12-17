"""Automatischer Report (HTML und PDF) zu einer Auswertung mit Quarto."""
import os
import re
import shutil
import subprocess
import unicodedata
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .io import read_dot_csv
from .pipeline import (HF_BAND, IGNORED_FOLDERS, MAX_GAP_S, MAX_INTERPOLATED_FRACTION, _reader_name, analyze_folder,
                       detect_name_source, find_recordings)

# Kennwerte im Report: Spalte, Bezeichnung, Einheit, Kurzname (Tabellenkopf)
REPORT_PARAMETERS = (
    ("rms_2d", "RMS horizontal", "m/s²"),
    ("rms_ml", "RMS mediolateral", "m/s²"),
    ("rms_ap", "RMS anteroposterior", "m/s²"),
    ("path_velocity_2d", "Mittlere Geschwindigkeit horizontal", "m/s³"),
    ("jerk", "JERK", "m²/s⁶"),
    ("rms_3d", "RMS 3D", "m/s²"),
    ("rms_hf_ml", "RMS mediolateral, oberes Band", "m/s²"),
    ("peak_freq_ml", "Frequenz des Maximums mediolateral, oberes Band", "Hz"),
)

# Darstellung (eine Datenreihe je Abbildung: eine Farbe, Text in Grautönen)
SERIES_COLOR = "#257de0"
TEXT_COLOR = "#3c3c3c"
GRID_COLOR = "#e3e3e3"


def find_quarto(quarto=None):
    """Pfad zum Quarto-Programm.

    Reihenfolge: Argument, Umgebungsvariable ``QUARTO_PATH``, ``quarto`` im ``PATH``, die
    mit Positron bzw. RStudio ausgelieferte Version.

    Parameters
    ----------
    quarto : str or Path, optional
        Ausdrücklich angegebener Pfad.

    Returns
    -------
    str or None
        Pfad oder ``None``, wenn Quarto nicht gefunden wird.
    """
    candidates = [quarto, os.environ.get("QUARTO_PATH"), shutil.which("quarto")]
    local = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs"
    programs = Path(os.environ.get("PROGRAMFILES", "C:/Program Files"))
    candidates += [local / "Positron/resources/app/quarto/bin/quarto.exe",
                   programs / "Positron/resources/app/quarto/bin/quarto.exe",
                   programs / "RStudio/resources/app/bin/quarto/bin/quarto.exe",
                   programs / "Quarto/bin/quarto.exe",
                   "/Applications/Positron.app/Contents/Resources/app/quarto/bin/quarto",
                   "/Applications/RStudio.app/Contents/Resources/app/quarto/bin/quarto"]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    return None


def resource(name):
    """Pfad einer mitgelieferten Datei (``bib.bib``, ``apa.csl``).

    Im installierten Paket unter ``imubalancepy/resources``, im Quellbaum unter ``docs``.
    """
    for base in (Path(__file__).parent / "resources", Path(__file__).resolve().parents[2] / "docs"):
        if (base / name).is_file():
            return base / name
    raise FileNotFoundError(f"{name} nicht gefunden.")


def natural_key(text):
    """Sortierschlüssel mit Zahlen als Zahlen (P2 vor P10)."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", str(text))]


def fmt(value, digits=3):
    """Zahl mit ``digits`` gültigen Stellen und Dezimalkomma; fehlend als „–“."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "–"
    if isinstance(value, (bool, np.bool_)):
        return "ja" if value else "nein"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return f"{value:.{digits}g}".replace(".", ",")


def md_table(df, align=None, caption=None, label=None):
    """Markdown-Tabelle (Pipe-Format) aus einem DataFrame mit bereits formatierten Werten.

    Mit ``caption`` und ``label`` erhält die Tabelle eine nummerierte Beschriftung
    (``Tabelle n``, Titel darunter, nach APA); Layout siehe ``docs/apa-tables.*``.
    """
    cols = [str(c) for c in df.columns]
    align = align or ["l"] + ["r"] * (len(cols) - 1)
    marks = {"l": ":---", "r": "---:", "c": ":---:"}
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(marks[a] for a in align) + " |"]
    for row in df.itertuples(index=False):
        cells = [unicodedata.normalize("NFC", str(v)).replace("|", "\\|") for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    if caption:
        lines += ["", f": {caption} {{#tbl-{label}}}" if label else f": {caption}"]
    return "\n".join(lines)


def naming_overview(results):
    """Häufigkeiten von Personen und Bedingungen und Hinweise auf mögliche Schreibfehler.

    Parameters
    ----------
    results : pandas.DataFrame
        Ergebnis von :func:`imubalancepy.analyze_folder`.

    Returns
    -------
    dict
        ``conditions`` und ``participants`` (Häufigkeiten), ``crosstab`` (Person ×
        Bedingung) und ``hints`` (Liste von Texten).
    """
    df = results.copy()
    df["condition"] = df["condition"].fillna("(ohne Bedingung)")
    conditions = df["condition"].value_counts()
    conditions = conditions.loc[sorted(conditions.index, key=lambda c: (-conditions[c], natural_key(c)))]
    participants = df["participant"].value_counts()
    participants = participants.loc[sorted(participants.index, key=natural_key)]
    crosstab = pd.crosstab(df["participant"], df["condition"])
    crosstab = crosstab.loc[sorted(crosstab.index, key=natural_key), list(conditions.index)]

    hints = []
    missing = results.loc[results["condition"].isna(), "recording"].tolist()
    if missing:
        hints.append("Namen ohne Trennzeichen (keine Bedingung erkennbar): " + ", ".join(missing))
    real = conditions.drop("(ohne Bedingung)", errors="ignore")
    rare = real[real < 0.5 * real.max()] if len(real) > 1 else real.iloc[:0]
    if len(rare):
        for cond, n in rare.items():
            who = df.loc[df["condition"] == cond, "recording"].tolist()
            hints.append(f"Seltene Bedingung `{cond}` ({n}×, häufigste Bedingung {real.max()}×): "
                         f"{', '.join(who)}")
    for label, counts in (("Bedingungen", real), ("Personen", participants)):
        groups = {}
        for name in counts.index:
            groups.setdefault(str(name).strip().lower(), []).append(str(name))
        for variants in groups.values():
            if len(variants) > 1:
                hints.append(f"{label}, die sich nur in Groß-/Kleinschreibung oder Leerzeichen "
                             f"unterscheiden: {', '.join(variants)}")
    stacked = crosstab.stack()
    duplicates = stacked[stacked > 1]
    for (person, cond), n in duplicates.items():
        hints.append(f"Mehrere Aufnahmen für {person} / {cond}: {int(n)}")
    regular = [c for c in real.index if c not in rare.index]  # seltene sind schon gemeldet
    for person in crosstab.index:
        absent = [c for c in regular if crosstab.loc[person, c] == 0]
        if absent:
            hints.append(f"{person}: keine Aufnahme für {', '.join(absent)}")
    return {"conditions": conditions, "participants": participants, "crosstab": crosstab, "hints": hints}


def condition_summary(results, column):
    """Deskriptive Statistik eines Kennwerts je Bedingung (n, M, SD, Median, Min, Max)."""
    df = results.dropna(subset=[column]).copy()
    df["condition"] = df["condition"].fillna("(ohne Bedingung)")
    rows = []
    for cond in sorted(df["condition"].unique(), key=natural_key):
        x = df.loc[df["condition"] == cond, column]
        rows.append({"Bedingung": cond, "n": len(x), "M": fmt(x.mean()),
                     "SD": fmt(x.std(ddof=1)) if len(x) > 1 else "–", "Median": fmt(x.median()),
                     "Min": fmt(x.min()), "Max": fmt(x.max())})
    return pd.DataFrame(rows)


def plot_parameters(results, path, parameters=REPORT_PARAMETERS):
    """Abbildung: Kennwerte je Bedingung (Boxplot mit Einzelwerten)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = results.copy()
    df["condition"] = df["condition"].fillna("(ohne Bedingung)")
    conds = sorted(df["condition"].unique(), key=natural_key)
    ncols = 2 if len(conds) > 6 else 3
    nrows = int(np.ceil(len(parameters) / ncols))
    width = min(14, max(8, 0.7 * len(conds) * ncols + 2))
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, 3.2 * nrows), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, (col, label, unit) in zip(axes.flat, parameters):
        data = [df.loc[df["condition"] == c, col].dropna().to_numpy() for c in conds]
        ax.boxplot(data, widths=0.5, showfliers=False, medianprops={"color": TEXT_COLOR, "linewidth": 1.5},
                   boxprops={"color": "#9c9c9c"}, whiskerprops={"color": "#9c9c9c"},
                   capprops={"color": "#9c9c9c"})
        for i, values in enumerate(data, start=1):
            jitter = rng.uniform(-0.15, 0.15, size=len(values))
            ax.scatter(i + jitter, values, s=22, color=SERIES_COLOR, edgecolor="white", linewidth=0.8,
                       zorder=3)
        ax.set_xticks(range(1, len(conds) + 1), conds, rotation=45 if len(conds) > 5 else 0,
                      ha="right" if len(conds) > 5 else "center")
        ax.set_title(f"{label} ({unit})", fontsize=10, color=TEXT_COLOR, loc="left")
        ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#9c9c9c")
        ax.tick_params(colors=TEXT_COLOR, labelsize=9)
    for ax in axes.flat[len(parameters):]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# Standardeinstellungen für write_report (wie create_report)
REPORT_DEFAULTS = {"folder": "", "pattern": "*.csv", "ignored_folders": list(IGNORED_FOLDERS), "name_sep": "_",
                   "name_from": "folder", "name_from_auto": False, "frame": "horizontal", "axes": "xyz",
                   "lowpass_hz": 3.5, "lowpass_order": 5, "window_s": 25.0, "max_fraction": MAX_INTERPOLATED_FRACTION,
                   "max_gap": MAX_GAP_S, "min_highpass_cycles": 2.0, "hf_band": HF_BAND,
                   "highpass_hz": 0.1, "highpass_order": 2, "detrend": "mean", "reader": "read_dot_csv"}


def _settings_table(settings):
    labels = {
        "folder": "Eingabeordner", "reader": "Einlesen (Datenformat)", "pattern": "Dateimuster", "ignored_folders": "Ignorierte Unterordner",
        "name_from": "Namensquelle (PN_Bedingung)", "name_sep": "Trennzeichen Person/Bedingung", "frame": "Körperachsen", "axes": "Sensorachsen (V, ML, AP)",
        "lowpass_hz": "Tiefpass (Hz)", "highpass_hz": "Hochpass (Hz)",
        "window_s": "Analysefenster (s)",
        "detrend": "Im Fenster vor RMS entfernt",
        "hf_band": "Oberes Band (Hz)",
        "max_fraction": "Ausschluss: Anteil ergänzter Proben über", "max_gap": "Ausschluss: Lücke länger als (s)",
    }
    rows = []
    for key, label in labels.items():
        value = settings.get(key)
        if key == "name_from":
            value = {"folder": "Ordnername", "file": "Dateiname"}.get(value, value)
            if settings.get("name_from_auto"):
                value += " (automatisch erkannt)"
        elif key == "frame":
            value = {"horizontal": "mit Neigungskorrektur (horizontal)",
                     "sensor": "Sensorachsen ohne Neigungskorrektur"}.get(value, value)
        elif key == "max_fraction":
            value = f"{100 * value:g} %".replace(".", ",")
        elif key == "detrend":
            value = {"quadratic": "quadratischer Trend", "linear": "linearer Trend", "mean": "Mittelwert",
                     None: "nichts"}.get(value, value)
        elif key in ("lowpass_hz", "highpass_hz"):
            order = settings.get(key.replace("_hz", "_order"))
            value = (("keiner (ungefiltert)" if key == "lowpass_hz" else "keiner") if value is None
                     else f"{fmt(value)} ({order}. Ordnung)")
        elif key == "hf_band":
            value = "nicht berechnet" if value is None else f"{fmt(value[0])}–{fmt(value[1])}"
        elif isinstance(value, (list, tuple)):
            value = ", ".join(map(str, value)) or "–"
        elif isinstance(value, float):
            value = fmt(value)
        elif value is None:
            value = "ganze Aufnahme"
        if key in ("folder", "pattern", "name_sep", "reader"):
            value = f"`{value}`"
        rows.append({"Einstellung": label, "Wert": value})
    return md_table(pd.DataFrame(rows), align=["l", "l"], caption="Einstellungen der Auswertung",
                    label="einstellungen")


def _methods(settings):
    cutoff = settings["lowpass_hz"]
    cutoff_text = (f"einem nullphasigen Butterworth-Tiefpass {settings['lowpass_order']}. Ordnung mit "
                   f"{fmt(cutoff)} Hz gefiltert" if cutoff else "nicht gefiltert")
    if settings["frame"] == "horizontal":
        frame_text = (
            "Die Achsen werden mit Neigungskorrektur bestimmt: vertikal ist die Lotrichtung aus der "
            "Orientierung des Sensors, anteroposterior die mittlere horizontale Richtung der nach hinten "
            "zeigenden Sensorachse, mediolateral steht senkrecht auf beiden. Damit geht die Neigung des "
            "Sensors nicht in ML und AP ein. @moenilssen1998 und @moenilssen2002 transformieren die "
            "Rumpfbeschleunigung aus demselben Grund in ein horizontal-vertikales System; ohne diese "
            "Korrektur war die Sensitivität im ruhigen Stand unzureichend [@moenilssen2002].")
    else:
        frame_text = (
            "Die Achsen sind die des Sensors (ohne Neigungskorrektur); bei geneigtem Sensor enthalten ML "
            "und AP Anteile der vertikalen Beschleunigung. @moenilssen2002 empfehlen eine "
            "Neigungskorrektur.")
    window = (f"die mittleren {fmt(settings['window_s'])} s" if settings["window_s"]
              else "die ganze Aufnahme")
    detrend = settings.get("detrend", "mean")
    mean_text = {
        "quadratic": ("jeweils nach Entfernen eines quadratischen Trends im Fenster wie bei "
                      "@moenilssen2002"),
        "linear": "jeweils nach Entfernen eines linearen Trends im Fenster",
        "mean": "jeweils um den Mittelwert im Fenster (wie die *rms distance* des COP)",
        None: "ohne Abzug des Mittelwerts im Fenster",
    }.get(detrend, f"nach Entfernen des Trends ({detrend})")
    highpass_hz = settings.get("highpass_hz")
    if highpass_hz:
        highpass_text = (
            f" Gleichanteil (etwa durch einen kleinen Fehler der geschätzten Lotrichtung) und Drift "
            f"durch langsame Schwankung entfernt ein nullphasiger Butterworth-Hochpass "
            f"{settings.get('highpass_order', 2)}. Ordnung mit {fmt(highpass_hz)} Hz, ebenfalls über die "
            f"ganze Aufnahme; das Entfernen von Neigung und Drift vor den Maßen empfehlen "
            f"@moenilssen2002, die Grenze von {fmt(highpass_hz)} Hz ist eine eigene, an Messdaten "
            f"geprüfte Festlegung (siehe Dokumentation des Pakets).")
    elif detrend in ("quadratic", "linear"):
        highpass_text = (" Gleichanteil und Drift werden ohne Hochpass als Trend im Fenster entfernt"
                         + (" [@moenilssen2002]." if detrend == "quadratic" else "."))
    else:
        highpass_text = " Ein Hochpass wird nicht angewandt."
    cycles = settings.get("min_highpass_cycles", 2.0)
    short_text = (f" Ebenso, wenn die Aufnahme kürzer als {fmt(cycles)} Schwingungen der "
                  f"Hochpass-Grenzfrequenz ist (hier {fmt(cycles / highpass_hz)} s), weil dann die "
                  f"Einschwingvorgänge des Hochpasses ins Fenster reichen." if highpass_hz else "")
    band = settings.get("hf_band")
    hf_text = ("" if band is None else f"""

**Oberes Band.** Getrennt davon wird der schnelle Anteil der *ungefilterten* horizontalen
Beschleunigung im selben Fenster beschrieben: RMS im Band {fmt(band[0])}–{fmt(band[1])} Hz
und Frequenz des Maximums (Welch-Spektrum, je ML und AP). Er geht nicht in die
Schwankungsmaße ein. Das Band umfasst ein Maximum bei etwa 5–7 Hz, das in Messungen auf
einem Balance-Kreisel vor allem mediolateral auftrat; seine Bedeutung ist nicht geklärt
(siehe Dokumentation des Pakets, Abschnitt Tiefpass).""")
    source = {"folder": "hier der Ordnername", "file": "hier der Dateiname"}[settings["name_from"]]
    name_text = (source + ", automatisch erkannt: gewählt wird die Quelle, in der dieselben "
                 "Bedingungen bei mehreren Personen vorkommen" if settings.get("name_from_auto")
                 else source + ", vorgegeben")
    return f"""
**Messprinzip.** Ein Inertialsensor am Rücken in Höhe L5 liegt nahe am Körperschwerpunkt
(COM) und misst dessen Beschleunigung näherungsweise direkt. Die Kraftmessplatte erfasst
dieselbe Größe indirekt, auf zwei Wegen [@winter1995]:

1. *Invertiertes Pendel.* Schwankt der Körper als starres Pendel um das Sprunggelenk, folgt
   aus dem Momentengleichgewicht $R\\,p - W\\,g = I\\,\\alpha$ mit $R = W = m\\,g_0$ und
   $\\ddot x_\\text{{COM}} = \\alpha\\,d$
   $$x_\\text{{COP}} - x_\\text{{COM}} = -\\frac{{I}}{{m\\,g_0\\,d}}\\;\\ddot x_\\text{{COM}}$$
   ($I$ Trägheitsmoment um das Sprunggelenk, $d$ Abstand Sprunggelenk–COM; Achse nach vorn
   positiv). Die Differenz von Druckmittelpunkt (COP) und COM ist also proportional zur
   horizontalen Beschleunigung des COM: Liegt der COP vor dem COM, wird dieser nach hinten
   beschleunigt [@winter1995, Gl. 1–2]. Gemessen korrelierten beide bei einer
   Versuchsperson im ruhigen Stand mit r = 0,94 [@winter1995, Abb. 3]. Für ein
   Doppelpendel (Sprunggelenk und Hüfte, gleichphasige Bewegung, AP-Richtung) enthält das
   auf der Plattform gemessene Moment ebenso neben der Lage des COM einen Term proportional
   zu dessen Beschleunigung [@geursen1976, Gl. 10].
2. *Impulssatz.* Die horizontale Bodenreaktionskraft geteilt durch die Körpermasse ist die
   horizontale Beschleunigung des COM, $\\ddot x_\\text{{COM}} = F_x / m$
   [@breniere1986; @winter1995].

Ein Messpunkt, der sich parallel zum COM bewegt, hat dieselbe Beschleunigung wie dieser
[@moenilssen2002]. Der Sensor an L5 misst daher näherungsweise dieselbe Größe, die die
Kraftmessplatte über die Scherkraft oder über COP − COM liefert. Das gilt nur so weit,
wie der Körper als invertiertes Pendel schwankt (Sprunggelenkstrategie; in
mediolateraler Richtung und bei Hüftstrategie ändert sich das Modell) [@winter1995] und
der Sensor sich parallel zum COM bewegt [@moenilssen2002]. Zudem gilt die Gleichwertigkeit
für die Beschleunigung, nicht für die Kennwerte: COP-Maße beschreiben einen Weg, die Maße
hier eine Beschleunigung. Empirisch korrelieren Schwankungsmaße aus der Beschleunigung in
Höhe L5 mit denen der Kraftmessplatte und unterscheiden Bedingungen ähnlich wie diese
[@mancini2011; @mancini2012; @mayagoitia2002; @moenilssen2002; @neville2015; @whitney2011];
die Absolutwerte beider Verfahren sind jedoch nicht direkt vergleichbar [@mayagoitia2002].

**Ablauf.** Fehlende Datenpakete werden über den Paketzähler erkannt und mit einem kubischen
Spline ergänzt; liegt nur die Beschleunigung im Sensorsystem vor, wird sie mit der
Orientierung ins Erdsystem gedreht und die Erdbeschleunigung abgezogen [Xsens DOT:
freie Beschleunigung `FreeAcc` im Erdsystem, @movella2023]. Körperachsen: vertikal (+ oben),
mediolateral (+ links), anteroposterior (+ hinten). {frame_text} Die Beschleunigung wird mit
{cutoff_text}; 3,5 Hz entspricht @mancini2011 und @mancini2012, die die Maße so für einen
Sensor an L5 gegen die Kraftmessplatte validierten.{highpass_text} Ausgewertet werden
{window} jeder Aufnahme.

**Kennwerte** [nach @mancini2012; Definitionen der COP-Maße nach @prieto1996]: RMS des
Betrags der horizontalen bzw. dreidimensionalen Beschleunigung und je Richtung (ML, AP),
{mean_text};
mittlere Geschwindigkeit als Länge des horizontalen Beschleunigungspfads je Sekunde
[*normalized path length*, @whitney2011]; JERK als ½ ∫ (da_AP/dt)² + (da_ML/dt)² dt
[@mancini2011; @mancini2012], hier auf die Dauer bezogen. JERK gilt als Maß der Glattheit
der Schwankung bzw. der Häufigkeit aktiver Korrekturen [@mancini2011].{hf_text}

**Ausschlussvorschlag.** Alle Aufnahmen werden ausgewertet. Ein Ausschluss wird
vorgeschlagen, wenn im Analysefenster mehr als {fmt(100 * settings['max_fraction'])} % der
Proben ergänzt wurden oder eine Lücke länger als {fmt(settings['max_gap'])} s ist: Über
längere Lücken schwingt der Spline über, sodass RMS und JERK überschätzt werden (Simulation
an Xsens-DOT-Daten mit 60 Hz; Einzelheiten in der Dokumentation des Pakets (`docs/dokumentation.qmd`)).{short_text}

**Namen.** Person und Bedingung stehen im Namen der Aufnahme nach dem Schema PN_Bedingung:
Er beginnt mit der Kennung der Person, nach dem ersten `{settings['name_sep']}` folgt die
Bedingung. Als Name dient der Ordner- oder der Dateiname ({name_text}); liegt eine Datei
direkt im Eingabeordner, immer ihr Dateiname. Unterordner
{', '.join(f'`{f}`' for f in settings['ignored_folders'])} (Groß-/Kleinschreibung egal)
enthalten verworfene Messungen und werden nicht ausgewertet.
"""


def write_report(results, out_dir, settings, ignored=(), title="Auswertung des Gleichgewichts im Stand"):
    """Schreibt den Report als Quarto-Dokument mit Abbildung und Literatur.

    Parameters
    ----------
    results : pandas.DataFrame
        Ergebnis von :func:`imubalancepy.analyze_folder`.
    out_dir : str or Path
        Ordner für den Report (wird angelegt).
    settings : dict
        Einstellungen der Auswertung (siehe :func:`create_report`); fehlende Einträge
        erhalten die Standardwerte (``REPORT_DEFAULTS``).
    ignored : sequence of Path, optional
        Übersprungene Dateien (z. B. in ``dropOut``).
    title : str, optional
        Titel.

    Returns
    -------
    Path
        Pfad der ``.qmd``-Datei.
    """
    from . import __version__

    out_dir = Path(out_dir)
    settings = {**REPORT_DEFAULTS, **settings}
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    for name in ("bib.bib", "apa.csl", "apa-tables.html", "apa-tables.typ"):
        shutil.copyfile(resource(name), out_dir / name)

    df = results.copy()
    if "error" not in df:
        df["error"] = np.nan
    if "exclude_suggested" not in df:
        df["exclude_suggested"] = False
    ok = df[df["error"].isna()]
    excluded = ok[ok["exclude_suggested"].astype(bool)]
    included = ok[~ok["exclude_suggested"].astype(bool)]
    naming = naming_overview(df)

    parts = [f"""---
title: "{title}"
subtitle: "IMUBalancePy {__version__} von Daniel Hamacher"
date: "{date.today().isoformat()}"
date-format: "DD.MM.YYYY"
lang: de
bibliography: bib.bib
csl: apa.csl
format:
  html:
    toc: true
    number-sections: true
    embed-resources: true
    format-links: false
    html-math-method: mathml
    html-q-tags: true
    include-in-header: apa-tables.html
  typst:
    toc: true
    include-before-body: apa-tables.typ
    number-sections: true
    papersize: a4
    citeproc: true
---
"""]
    parts.append(f"""
## Überblick

| Merkmal | Anzahl |
|:---|---:|
| Ausgewertete Dateien | {len(df)} |
| davon fehlerfrei ausgewertet | {len(ok)} |
| davon mit Ausschlussvorschlag | {len(excluded)} |
| Übersprungene Dateien (verworfene Messungen) | {len(ignored)} |
| Personen | {df['participant'].nunique()} |
| Bedingungen | {df['condition'].nunique()} |

: Überblick über die ausgewerteten Dateien {{#tbl-ueberblick}}

Die Ergebnisse stehen in `balance_results.ods` (Blatt "Einstellungen und Konstanten": für
alle Aufnahmen gleiche Werte und Einstellungen; Blatt "Ergebnisse je Aufnahme": eine Zeile je
Aufnahme; Blatt "Erklärung der Variablen": Einheiten und Erklärungen).

### Einstellungen

{_settings_table(settings)}

## Methode
{_methods(settings)}
""")

    cond_table = pd.DataFrame({"Bedingung": naming["conditions"].index,
                               "Aufnahmen": naming["conditions"].values})
    hints = "\n".join(f"- {h}" for h in naming["hints"]) or "- keine Auffälligkeiten"
    parts.append(f"""
## Personen und Bedingungen

Häufigkeiten der aus den Namen gelesenen Bedingungen und Personen. Seltene Bedingungen
(weniger als halb so oft wie die häufigste),
Schreibvarianten, fehlende oder doppelte Kombinationen deuten auf Schreibfehler in den
Namen hin.

### Hinweise

{hints}

### Bedingungen

{md_table(cond_table, caption="Häufigkeit der Bedingungen", label="bedingungen")}

Anzahl der Personen: {len(naming["participants"])}. Die Zuordnung je Aufnahme steht im Blatt
"Ergebnisse je Aufnahme" von `balance_results.ods`.
""")

    quality_rows = []
    for row in excluded.sort_values("recording", key=lambda s: s.map(natural_key)).itertuples():
        quality_rows.append({"Aufnahme": row.recording, "Ergänzt im Fenster": fmt(100 * row.fraction_interpolated_window, 2) + " %",
                             "Längste Lücke (s)": fmt(row.max_gap_window_s, 2), "Grund": row.exclude_reason})
    excl_text = (md_table(pd.DataFrame(quality_rows), caption="Aufnahmen mit Ausschlussvorschlag",
                          label="ausschluss") if quality_rows else "Keine Aufnahme betroffen.")
    errors = df[df["error"].notna()]
    err_text = (md_table(errors[["file", "error"]].rename(columns={"file": "Datei", "error": "Fehler"}),
                         align=["l", "l"], caption="Fehler beim Einlesen oder Auswerten", label="fehler")
                if len(errors) else "Keine Fehler.")
    ignored_text = ("\n".join(f"- `{unicodedata.normalize('NFC', Path(p).as_posix())}`" for p in ignored)
                    if ignored
                    else "Keine Dateien übersprungen.")
    gaps = ok[ok["n_interpolated"] > 0]
    tilt = ok["sensor_tilt_deg"]
    up = int((ok["vertical_alignment"] > 0).sum())
    heading = ok["heading_consistency"].dropna()
    offset_text = ""
    if "mean_ml" in ok:
        offset = np.hypot(ok["mean_ml"], ok["mean_ap"]).median()
        offset_text = (f" Mittelwert der horizontalen Beschleunigung im Fenster (Gleichanteil): Median "
                       f"{fmt(ok['mean_ml'].abs().median(), 3)} m/s² (ML), {fmt(ok['mean_ap'].abs().median(), 3)} m/s² (AP); "
                       f"das entspricht einem Fehler der geschätzten Lotrichtung von etwa "
                       f"{fmt(np.degrees(np.arcsin(min(offset / 9.80665, 1.0))), 2)}°"
                       + (" und wird vor den RMS-Maßen entfernt."
                          if settings.get("highpass_hz") or settings.get("detrend") else "."))
    heading_text = (f" Die Richtung der nach hinten zeigenden Sensorachse war über die Aufnahmen "
                    f"stabil (`heading_consistency` {fmt(heading.min())} bis {fmt(heading.max())}; "
                    f"1 = gleichbleibend)." if len(heading) else "")
    parts.append(f"""
## Datenqualität

### Fehlende Datenpakete

{len(gaps)} von {len(ok)} Aufnahmen enthalten ergänzte Proben (ganze Aufnahme); in
{int((ok['n_interpolated_window'] > 0).sum())} davon liegen sie im Analysefenster.

### Ausschlussvorschläge

{excl_text}

### Sensorlage

Die vertikale Sensorachse zeigte in {up} Aufnahmen nach oben und in {len(ok) - up} nach
unten; die Vorzeichen werden jeweils angepasst. Neigung gegen die Lotrichtung: Median
{fmt(tilt.median(), 2)}°, Bereich {fmt(tilt.min(), 2)}–{fmt(tilt.max(), 2)}°.{heading_text}{offset_text}

### Fehler beim Einlesen oder Auswerten

{err_text}

### Übersprungene Dateien

{ignored_text}
""")

    parameters = [p for p in REPORT_PARAMETERS if p[0] in included]  # z. B. ohne oberes Band (hf_band=None)
    plot_parameters(included, out_dir / "figures" / "kennwerte.png", parameters)
    summaries = "\n\n".join(
        md_table(condition_summary(included, col).rename(columns={"n": "*n*", "M": "*M*", "SD": "*SD*"}),
                 caption=f"{label} ({unit}) je Bedingung",
                 label=col.replace("_", "-"))
        for col, label, unit in parameters)
    parts.append(f"""
## Kennwerte je Bedingung

Ohne die {len(excluded)} Aufnahme(n) mit Ausschlussvorschlag ({len(included)} Aufnahmen).
Die Werte beschreiben die Stichprobe; Vergleiche zwischen Bedingungen sind nicht
Gegenstand dieses Reports.

![Kennwerte je Bedingung (Box: Quartile und Median, Punkte: Aufnahmen)](figures/kennwerte.png){{#fig-kennwerte}}

{summaries}

*Anmerkung.* *n* = Anzahl der Aufnahmen, *M* = Mittelwert, *SD* = Standardabweichung,
Min/Max = kleinster/größter Wert.
""")

    parts.append("""
## Literatur

::: {#refs}
:::
""")
    qmd = out_dir / "balance_report.qmd"
    qmd.write_text("\n".join(parts), encoding="utf-8")
    return qmd


def render_report(qmd, quarto=None):
    """Erzeugt HTML und PDF aus dem Report mit Quarto.

    Parameters
    ----------
    qmd : str or Path
        Quarto-Dokument aus :func:`write_report`.
    quarto : str or Path, optional
        Pfad zu Quarto, sonst :func:`find_quarto`.

    Returns
    -------
    list of Path
        Erzeugte Dateien (HTML, PDF).
    """
    qmd = Path(qmd)
    exe = find_quarto(quarto)
    if exe is None:
        raise FileNotFoundError("Quarto nicht gefunden; Pfad mit quarto=... bzw. --quarto angeben.")
    outputs = []
    for fmt_name, suffix in (("html", ".html"), ("typst", ".pdf")):
        subprocess.run([exe, "render", qmd.name, "--to", fmt_name], cwd=qmd.parent, check=True,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
        outputs.append(qmd.with_suffix(suffix))
    strip_unused_icons(outputs[0])
    return outputs


_ICON_RULE = re.compile(r'\.(bi-[a-z0-9-]+)::?before\s*\{\s*content:\s*"[^"]*";?\s*\}\s*')


def strip_unused_icons(html):
    """Entfernt ungenutzte Icon-Regeln (Bootstrap Icons) aus einer eigenständigen HTML-Datei.

    Quarto bettet die CSS-Regeln aller rund 2000 Icons ein. Regeln, deren Klasse sonst nirgends
    in der Datei vorkommt (auch nicht in eingebettetem JavaScript), werden entfernt; die Datei
    wird kleiner, die Darstellung bleibt gleich.

    Parameters
    ----------
    html : str or Path
        HTML-Datei (wird überschrieben).
    """
    html = Path(html)
    text = html.read_text(encoding="utf-8")
    counts = {}
    for name in re.findall(r"bi-[a-z0-9-]+", text):
        counts[name] = counts.get(name, 0) + 1
    text = _ICON_RULE.sub(lambda m: "" if counts.get(m.group(1), 0) <= 1 else m.group(0), text)
    html.write_text(text, encoding="utf-8")


def create_report(folder, out_dir="output", pattern="*.csv", exclude=(), name_sep="_", name_from="auto", window_s=25.0,
                  lowpass_hz=3.5, lowpass_order=5, frame="horizontal", axes=("x", "y", "z"),
                  max_fraction=MAX_INTERPOLATED_FRACTION, max_gap=MAX_GAP_S, hf_band=HF_BAND, highpass_hz=0.1,
                  highpass_order=2, detrend="mean", render=True, quarto=None, **kwargs):
    """Wertet einen Ordner aus und erzeugt Ergebnistabelle und Report.

    Parameters
    ----------
    folder : str or Path
        Eingabeordner.
    out_dir : str or Path, optional
        Ausgabeordner: ``balance_results.ods`` und Unterordner ``report``.
    pattern, exclude, name_sep, name_from
        Siehe :func:`imubalancepy.analyze_folder`.
    window_s, lowpass_hz, lowpass_order, max_fraction, max_gap, hf_band, highpass_hz, highpass_order, detrend
        Siehe :func:`imubalancepy.analyze_data`.
    frame, axes
        Siehe :func:`imubalancepy.body_acceleration`.
    render : bool, optional
        HTML und PDF mit Quarto erzeugen (sonst nur das ``.qmd``).
    quarto : str or Path, optional
        Pfad zu Quarto.
    **kwargs
        Weitere Argumente für :func:`imubalancepy.analyze_data`.

    Returns
    -------
    results : pandas.DataFrame
        Ergebnisse je Aufnahme.
    files : list of Path
        Report-Dateien (``.qmd`` und ggf. HTML, PDF).
    """
    folder = Path(folder)
    files, ignored = find_recordings(folder, pattern, exclude)
    name_from_auto = name_from == "auto"
    if name_from_auto:
        name_from = detect_name_source(files, folder, name_sep)
    results = analyze_folder(folder, pattern, exclude, out_dir, name_sep=name_sep,
                             name_from="auto" if name_from_auto else name_from,
                             window_s=window_s,
                             lowpass_hz=lowpass_hz, lowpass_order=lowpass_order, frame=frame, axes=axes,
                             max_fraction=max_fraction,
                             max_gap=max_gap, hf_band=hf_band, highpass_hz=highpass_hz,
                             highpass_order=highpass_order, detrend=detrend, **kwargs)
    settings = {"folder": folder.as_posix(), "pattern": pattern,
                "ignored_folders": [*IGNORED_FOLDERS, *exclude], "name_sep": name_sep, "name_from": name_from,
                "name_from_auto": name_from_auto, "frame": frame,
                "axes": "".join(axes), "lowpass_hz": lowpass_hz, "lowpass_order": lowpass_order, "window_s": window_s,
                "max_fraction": max_fraction, "max_gap": max_gap, "hf_band": hf_band,
                "highpass_hz": highpass_hz, "highpass_order": highpass_order, "detrend": detrend,
                **{k: kwargs[k] for k in ("min_highpass_cycles", "require_complete") if k in kwargs},
                "reader": _reader_name(kwargs.get("reader", read_dot_csv))}
    qmd = write_report(results, Path(out_dir) / "report", settings,
                       [p.relative_to(folder) for p in ignored])
    files = [qmd]
    if render:
        files += render_report(qmd, quarto)
    return results, files
