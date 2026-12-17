# Todo

## Auswertung

- [ ] Ursache der 5–7-Hz-Komponente in den DOT-Daten klären (Befestigung, Untergrund,
  Messaufbau); siehe `docs/dokumentation.qmd`, Abschnitt Tiefpass.
- [ ] Frequenzmaße (z. B. Zentroidfrequenz nach Mancini et al., 2012) ergänzen?
- [ ] Ergänzung langer Lücken: kubischer Spline schwingt über (siehe
  `docs/dokumentation.qmd`, Ausschlussvorschlag); ggf. andere Interpolation prüfen.

## Erledigt

- [x] Vorbereitung 1.0: einheitliche Filternamen (`lowpass_hz`, `highpass_hz`), Hochpass
  0,1 Hz gegen Gleichanteil und Drift, allgemeiner CSV-Reader (`read_imu_csv`,
  `--format csv`), Ausschlussvorschlag für zu kurze Aufnahmen, Mindestversionen der
  Abhängigkeiten, Tests auf GitHub, stabile Schnittstelle dokumentiert.
- [x] Grenzfrequenz 3,5 Hz als Standard, andere über `cutoff`.
- [x] Neigungskorrektur: Standard `frame="horizontal"`, Option `frame="sensor"`; nur mit
  Orientierungsdaten möglich.
- [x] Ausschlusskriterien: alle Aufnahmen werden ausgewertet; Vorschlag
  `exclude_suggested` bei > 2 % ergänzten Proben oder Lücke > 0,1 s im Fenster.
- [x] Automatischer Report (HTML, PDF).
- [x] Lizenz: GPL-3.0-or-later (Code), CC BY-SA 4.0 (Doku, Beispiele).
- [x] Simulierte Beispieldaten mit Auswertung in `examples/`.
