# IMUBalancePy

Python-Paket zur Auswertung von Gleichgewichtsmessungen im Stand (Haltungskontrolle) mit einem
Inertialsensor (IMU) am Rücken in Höhe L5, nahe dem Körperschwerpunkt. Berechnet werden
Schwankungsmaße der Beschleunigung (RMS, mittlere Geschwindigkeit, JERK), getrennt nach
mediolateral und anteroposterior, mit Neigungskorrektur und einem automatischen Report
(HTML und PDF). Allgemein für IMUs mit Beschleunigung und (für die Neigungskorrektur)
Orientierung; Reader für die Xsens DOT und für allgemeine CSV-Dateien enthalten.

**Dokumentation:** [online lesen](https://danielhamacher.github.io/IMUBalancePy/) –
[Dokumentation](https://danielhamacher.github.io/IMUBalancePy/dokumentation.html) ([PDF](https://danielhamacher.github.io/IMUBalancePy/dokumentation.pdf)),
[Funktionsreferenz](https://danielhamacher.github.io/IMUBalancePy/funktionen.html) ([PDF](https://danielhamacher.github.io/IMUBalancePy/funktionen.pdf)). Die PDFs jeder
Version hängen außerdem an den
[Releases](https://github.com/danielhamacher/IMUBalancePy/releases).

## Installation

Voraussetzung: Python ≥ 3.11. Für den Report (HTML, PDF) zusätzlich
[Quarto](https://quarto.org); es wird im `PATH`, über `QUARTO_PATH` und in Positron- bzw.
RStudio-Installationen gesucht, sonst den Pfad angeben (`--quarto <pfad>` bzw.
`create_report(..., quarto=...)`). Ohne Quarto funktionieren Auswertung und Ergebnistabelle.

**Aus einer Wheel-Datei** (ohne Zugang zu GitHub, z. B. zum Weitergeben): Jede Version liegt
als Datei `imubalancepy-<version>-py3-none-any.whl` im Ordner [`wheels/`](wheels/) des
Repositorys und bei den [Releases](https://github.com/danielhamacher/IMUBalancePy/releases). Die
Datei läuft unter Windows, macOS und Linux; die Abhängigkeiten (numpy, pandas …) lädt pip
bei der Installation von PyPI:

```bash
pip install imubalancepy-1.0.2-py3-none-any.whl
```

**Direkt aus GitHub** in eine bestehende Python-Umgebung (z. B. für Skripte, Jupyter oder
Positron):

```bash
pip install "git+https://github.com/danielhamacher/IMUBalancePy.git"          # aktueller Stand
pip install "git+https://github.com/danielhamacher/IMUBalancePy.git@v1.0.2"   # feste Version
```

**Als Abhängigkeit in einem eigenen uv-Projekt:** [uv](https://docs.astral.sh/uv/) ist ein
schneller Paket- und Projektmanager für Python (Ersatz für pip und venv). Wer ein eigenes
Auswerteprojekt mit uv verwaltet, bindet IMUBalancePy dort so ein:

```bash
uv add "git+https://github.com/danielhamacher/IMUBalancePy.git@v1.0.2"
```

Der Befehl trägt das Paket als Abhängigkeit in die `pyproject.toml` des eigenen Projekts ein,
hält den genauen Stand in `uv.lock` fest und installiert es in dessen Umgebung (`.venv`).
Danach z. B. `uv run python mein_skript.py`. Ohne `@v1.0.2` wird der aktuelle Stand verwendet.

**Aus einer lokalen Kopie** (z. B. zum Weiterentwickeln):

```bash
git clone https://github.com/danielhamacher/IMUBalancePy.git
cd IMUBalancePy
pip install -e .        # oder mit uv: uv sync
```

Prüfen: `python -c "import imubalancepy; print(imubalancepy.__version__)"`; Tests im
Projektordner mit `uv run pytest`.

## Verwendung

Kommandozeile (alle CSV-Dateien eines Ordners, rekursiv):

```bash
uv run imubalancepy data/Logs --out ergebnisse
```

Eigene Messdaten (`data/`) und ihre Ergebnisse (`ergebnisse/`) werden nicht versioniert;
`output/` enthält die versionierte Beispielauswertung (siehe unten). Ohne `--out` wird nach
`output/` geschrieben.

Ergebnis: `ergebnisse/balance_results.ods` mit den Blättern „Einstellungen und Konstanten“
(für alle Aufnahmen gleiche Werte und Einstellungen, mit Einheit und Erklärung), „Ergebnisse
je Aufnahme“ (eine Zeile je Aufnahme) und „Erklärung der Variablen“, dazu der Report
`ergebnisse/report/balance_report.html` bzw. `.pdf`.

- **Namen:** Person und Bedingung stehen im Namen nach dem Schema `PN_Bedingung`
  (z. B. `VP1_Boden`), im Ordner- oder im Dateinamen; die Quelle wird automatisch erkannt
  oder mit `--name-from folder|file` vorgegeben. Der Report zeigt die Häufigkeiten, damit
  Schreibfehler auffallen.
- **Verworfene Messungen:** Ordner `dropOut` (beliebige Groß-/Kleinschreibung) werden immer
  übersprungen; weitere mit `--exclude`.
- **Standard:** Tiefpass 3,5 Hz (`--lowpass`), Neigungskorrektur (`--frame horizontal`;
  ohne: `--frame sensor`), mittlere 25 s (`--window`). Zusätzlich RMS und Frequenz des
  Maximums der ungefilterten Beschleunigung im oberen Band 4–9 Hz (`--hf-band`).
  Gleichanteil und Drift entfernt ein Hochpass 0,1 Hz (`--highpass`, `0` = keiner); wie
  bei Moe-Nilssen & Helbostad (2002) als quadratischer Trend: `--highpass 0 --detrend
  quadratic`.
- **Ausschlussvorschlag:** Alle Aufnahmen werden ausgewertet; `exclude_suggested` und
  `exclude_reason` schlagen einen Ausschluss wegen fehlender Daten vor (Schwellen
  `--max-fraction`, `--max-gap`) oder wenn eine Aufnahme für den Hochpass zu kurz ist.
- **Andere Sensoren:** allgemeine CSV-Dateien mit `--format csv`, Abtastrate `--fs` (oder
  Zeitspalte `--time-col`) und Zuordnung der Spalten, z. B.
  `--columns Quat_W=qw Quat_X=qx Quat_Y=qy Quat_Z=qz FreeAcc_X=ax FreeAcc_Y=ay FreeAcc_Z=az`.
- Ohne Report: `--no-report`.

### In Python

Alle Funktionen der Kommandozeile stehen auch in Python zur Verfügung, mit denselben
Einstellungen als Argumente (`lowpass_hz`, `frame`, `window_s`, `name_from` …; Übersicht in
der [Dokumentation](https://danielhamacher.github.io/IMUBalancePy/dokumentation.html), Abschnitt Auswerteoptionen). Alle Funktionen
mit Argumenten, Rückgabe und Beispielen beschreibt die
[Funktionsreferenz](https://danielhamacher.github.io/IMUBalancePy/funktionen.html). Die
Beispiele laufen mit den mitgelieferten Beispieldaten.

**1. Ganzen Ordner auswerten, mit Tabelle und Report** (wie die Kommandozeile):

```python
from imubalancepy import create_report

results, files = create_report("examples/data", out_dir="ergebnisse")
# results: pandas.DataFrame, eine Zeile je Aufnahme
# files:   balance_report.qmd, .html, .pdf (ohne Quarto: render=False, nur .qmd)
```

**2. Nur auswerten und selbst weiterrechnen** (ohne Report):

```python
from imubalancepy import analyze_folder

res = analyze_folder("examples/data", out_dir="ergebnisse")   # out_dir=None: keine Datei
ok = res[~res["exclude_suggested"]]                              # ohne Ausschlussvorschläge
ok.groupby("condition")[["rms_ml", "rms_ap", "jerk"]].mean()
```

**3. Eine einzelne Aufnahme:**

```python
from imubalancepy import analyze_recording

one = analyze_recording("examples/data/VP1_Boden/Xsens DOT_20260302_090132_234.csv", lowpass_hz=5)
one["rms_ml"], one["rms_ap"], one["exclude_suggested"]          # dict mit allen Kennwerten
```

**4. Daten, die schon als DataFrame vorliegen, oder andere Sensoren:**

```python
from imubalancepy import analyze_data, read_dot_csv

data, meta = read_dot_csv("examples/data/VP1_Boden/Xsens DOT_20260302_090132_234.csv")
r = analyze_data(data, fs=60, window_s=20)
```

`analyze_data` erwartet die Spalten `Quat_W/X/Y/Z` (oder Euler-Winkel) und `FreeAcc_X/Y/Z`
(oder `Acc_X/Y/Z`), optional `PacketCounter`; ohne Orientierung nur `Acc_X/Y/Z` mit
`frame="sensor"`. Sensorachsen: x vertikal, y mediolateral, z nach hinten; andere Zuordnung
über `axes`. CSV-Dateien anderer Sensoren liest `read_imu_csv` (z. B.
`analyze_folder(..., reader=functools.partial(read_imu_csv, fs=100, columns={...}))`).
Für andere Dateiformate einen eigenen Reader übergeben:
`analyze_recording(path, reader=mein_reader)` bzw. `analyze_folder(..., reader=mein_reader)`,
wobei `mein_reader(path)` ein Paar `(data, meta)` liefert (DataFrame wie oben und ein dict,
z. B. mit `OutputRate`).

**5. Ergebnistabelle wieder einlesen:**

```python
import pandas as pd

sheets = pd.read_excel("ergebnisse/balance_results.ods", sheet_name=None)
res = sheets["Ergebnisse je Aufnahme"]
```

Ausführliche Beschreibungen stehen in den Docstrings, z. B. `help(imubalancepy.analyze_data)`.

## Aufbau

| Pfad | Inhalt |
|---|---|
| `src/imubalancepy/io.py` | Einlesen (Xsens-DOT-CSV, allgemeine CSV) |
| `src/imubalancepy/preprocessing.py` | Lücken, freie Beschleunigung, Körperachsen, Filter, Fenster |
| `src/imubalancepy/balance.py` | Schwankungsmaße |
| `src/imubalancepy/pipeline.py` | Auswertung von Aufnahmen und Ordnern, Namen, Kommandozeile |
| `src/imubalancepy/report.py` | automatischer Report (Quarto, HTML und PDF) |
| `docs/dokumentation.qmd` | Dokumentation: Versuchsablauf, Verfahren, Auswerteoptionen mit Begründungen und Literatur |
| `docs/funktionen.qmd` | Funktionsreferenz: Kommandozeile und Python-Funktionen mit Argumenten, Rückgabe und Beispielen |
| `docs/index.html` | Startseite der Online-Dokumentation (GitHub Pages) |
| `.github/workflows/` | Tests; Rendern der Dokumentation für GitHub Pages und als PDF an den Releases |
| `.github/dependabot.yml`, `SECURITY.md` | Aktualisierung der Actions; Meldung von Sicherheitslücken |
| `docs/bib.bib`, `docs/apa.csl` | Literatur (BibTeX) und Zitierstil APA 7 |
| `docs/literatur.md` | Literaturverzeichnis mit Verwendung im Code |
| `examples/` | simulierte Beispieldaten und ihr Generator |
| `wheels/` | installierbare Wheel-Datei jeder Version |
| `output/` | Auswertung der Beispieldaten (Tabelle und Report) |
| `data/`, `ergebnisse/` | lokale Messdaten und Ergebnisse (nicht versioniert) |

## Beispiel

`examples/data/` enthält **simulierte** Aufnahmen im Format der Xsens-DOT-App (keine Daten
von Personen): Personen `VP1`–`VP8`, Bedingungen `Boden`, `Matte` und `Tandem`. Die
Schwankung nimmt in dieser Reihenfolge zu; die Größenordnung entspricht realen Messungen.
Absichtlich eingebaut sind Auffälligkeiten, die der Report meldet: eine Schreibvariante
(`VP3_matte`), ein Schreibfehler (`VP7_Tandm`), eine fehlende Bedingung (`VP5`), eine
Aufnahme mit fehlenden Proben (`VP6_Matte`, Ausschlussvorschlag) und ein Ordner `dropOut`.
Die fertige Auswertung liegt in `output/` (`balance_results.ods`,
`report/balance_report.html` und `.pdf`).

```bash
uv run python examples/make_example_data.py              # Beispieldaten neu erzeugen
uv run imubalancepy examples/data --out output           # auswerten
```

## Daten

Messdaten von Versuchspersonen werden nicht versioniert.

## Lizenz

- **Code** (`src/`, `tests/`, `examples/make_example_data.py`):
  [GNU General Public License, Version 3 oder später](https://www.gnu.org/licenses/gpl-3.0.html)
  (GPL-3.0-or-later); Volltext in `LICENSE`. Nutzung, Veränderung und Weitergabe sind frei,
  auch kommerziell; weitergegebene veränderte Fassungen müssen ebenfalls unter der GPL und
  mit Quellcode stehen.
- **Dokumentation, Beispieldaten und Beispielauswertung** (`docs/`, `examples/data/`,
  `output/`): [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.de)
  (Namensnennung – Weitergabe unter gleichen Bedingungen); Volltext in
  `LICENSE-CC-BY-SA-4.0.txt`.
- Ausgenommen ist der Zitierstil `docs/apa.csl` (Citation Style Language) mit eigener Lizenz
  (CC BY-SA 3.0, siehe Datei).

Bei wissenschaftlicher Verwendung bitte nach `CITATION.cff` zitieren.
