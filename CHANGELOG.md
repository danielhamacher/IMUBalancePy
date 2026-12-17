# Änderungen

Format nach [Keep a Changelog](https://keepachangelog.com/de/1.1.0/), Versionsnummern nach
[Semantic Versioning](https://semver.org/lang/de/): Funktionen in `imubalancepy.__all__`
mit Argumenten und Standardwerten, Optionen der Kommandozeile sowie Spalten und Blätter
der Ergebnistabelle ändern sich nur mit einer neuen Hauptversion.

## [Unreleased]

## [1.0.3] – 2026-12-17

### Geändert
- GitHub Actions auf neue Hauptversionen (`actions/checkout` 7, `upload-artifact` 7,
  `download-artifact` 8, `upload-pages-artifact` 4, `deploy-pages` 5, `setup-uv` 7).

### Sicherheit
- Workflows: Das automatische GitHub-Token darf standardmäßig nur lesen; nur die Jobs, die
  die Webseite veröffentlichen bzw. PDFs an ein Release hängen, erhalten Schreibrechte
  (Befund von CodeQL).

## [1.0.2] – 2026-12-17

### Hinzugefügt
- `SECURITY.md`: unterstützte Versionen und vertrauliche Meldung von Sicherheitslücken
  (Private Vulnerability Reporting).
- `.github/dependabot.yml`: monatliche Prüfung der GitHub Actions auf neue Versionen.

### Behoben
- PDF (Dokumentation, Funktionsreferenz, Report): Die Beschriftung einer Tabelle steht
  nicht mehr allein am Seitenende, sondern bleibt bei der Tabelle.

## [1.0.1] – 2026-12-17

### Hinzugefügt
- Online-Dokumentation auf GitHub Pages (https://danielhamacher.github.io/IMUBalancePy/): Dokumentation und
  Funktionsreferenz als HTML und PDF, bei jedem Push nach `main` automatisch gerendert
  (Workflow `docs.yml`, Startseite `docs/index.html`).
- Dokumentation und Funktionsreferenz als PDF an jedem Release (automatisch beim
  Veröffentlichen; nachträglich über den Workflow mit Angabe des Tags).

## [1.0.0] – 2026-12-17

Erste veröffentlichte Version.

### Auswertung
- Gleichgewicht im Stand aus der Beschleunigung einer IMU in Höhe L5 als Näherung für den
  Körperschwerpunkt; allgemein für IMUs mit Orientierung (Quaternion oder Euler-Winkel)
  und freier Beschleunigung oder Beschleunigung im Sensorsystem.
- Vorverarbeitung: fehlende Pakete über den Paketzähler erkennen und ergänzen,
  Körperachsen vertikal, mediolateral, anteroposterior mit Neigungskorrektur
  (`frame="horizontal"`) oder in Sensorachsen, nullphasiger Butterworth-Tiefpass
  (Standard 3,5 Hz) und -Hochpass gegen Gleichanteil und Drift (Standard 0,1 Hz),
  mittleres Analysefenster (Standard 25 s).
- Kennwerte: RMS (3D, horizontal, ML, AP), mittlere Geschwindigkeit, JERK,
  Gleichanteil und Drift; schneller Anteil im oberen Frequenzband (Standard 4–9 Hz) aus
  der ungefilterten Beschleunigung. Optional quadratischer Trend wie bei
  Moe-Nilssen & Helbostad (2002) statt Hochpass.
- Alle Aufnahmen werden ausgewertet; Ausschluss wird nur vorgeschlagen (ergänzte Proben,
  Lücken, für den Hochpass zu kurze Aufnahmen).

### Ein- und Ausgabe
- Einlesen von Xsens-DOT-Exporten (`read_dot_csv`) und allgemeinen CSV-Dateien
  (`read_imu_csv`, Kommandozeile `--format csv`); eigene Reader möglich.
- Namen nach dem Schema `PN_Bedingung` aus Ordner- oder Dateinamen, automatisch erkannt;
  Ordner `dropOut` werden übersprungen.
- Ergebnistabelle `balance_results.ods` mit Einstellungen und Konstanten, Ergebnissen je
  Aufnahme und Erklärung der Variablen.
- Report als HTML und PDF (Quarto) mit Methoden, Literatur, Datenqualität und
  Kennwerten je Bedingung.
- Kommandozeile `imubalancepy` und Python-Schnittstelle.

### Dokumentation und Projekt
- Dokumentation (`docs/dokumentation.qmd`) mit Begründung der Verfahren und
  Standardwerte, Funktionsreferenz (`docs/funktionen.qmd`), Literaturverzeichnis
  (`docs/literatur.md`); Tabellen nach APA.
- Simulierte Beispieldaten (`examples/data/`) mit Auswertung (`output/`).
- Tests mit pytest, automatisch auf GitHub (Python 3.11–3.14, Linux und Windows).
- Lizenz: Code GPL-3.0-or-later, Dokumentation und Beispiele CC BY-SA 4.0.

[Unreleased]: https://github.com/danielhamacher/IMUBalancePy/compare/v1.0.3...HEAD
[1.0.3]: https://github.com/danielhamacher/IMUBalancePy/compare/v1.0.2...v1.0.3
[1.0.2]: https://github.com/danielhamacher/IMUBalancePy/compare/v1.0.1...v1.0.2
[1.0.1]: https://github.com/danielhamacher/IMUBalancePy/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/danielhamacher/IMUBalancePy/releases/tag/v1.0.0
