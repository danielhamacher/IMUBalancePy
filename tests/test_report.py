import pandas as pd

from imubalancepy.report import create_report, fmt, naming_overview, strip_unused_icons

from test_pipeline import write_dot_csv


def test_fmt():
    assert fmt(0.12345) == "0,123" and fmt(float("nan")) == "–" and fmt(3) == "3" and fmt(True) == "ja"


def test_naming_overview_hints():
    names = ["VP1_Boden", "VP2_Boden", "VP3_Boden", "VP1_Matte", "VP2_Matte", "VP3_Matte", "VP3_Mate", "VP4_boden", "VP5"]
    df = pd.DataFrame({"recording": names,
                       "participant": [n.split("_")[0] for n in names],
                       "condition": [n.split("_")[1] if "_" in n else None for n in names]})
    hints = "\n".join(naming_overview(df)["hints"])
    assert "VP5" in hints  # ohne Bedingung
    assert "`Mate`" in hints  # seltene Bedingung
    assert "Boden, boden" in hints  # Schreibvariante
    assert "VP4: keine Aufnahme für Boden, Matte" in hints and "keine Aufnahme für Mate," not in hints


def test_create_report_without_render(tmp_path):
    for name in ("VP1_A", "VP1_B", "VP2_A", "VP2_B"):
        write_dot_csv(tmp_path / "in" / name / "rec.csv")
    write_dot_csv(tmp_path / "in" / "dropOut" / "VP3_A" / "rec.csv")
    results, files = create_report(tmp_path / "in", tmp_path / "out", render=False)
    assert len(results) == 4
    text = files[0].read_text(encoding="utf-8")
    assert "@mancini2012" in text and "#refs" in text
    assert "dropOut/VP3_A/rec.csv" in text
    assert (tmp_path / "out" / "report" / "figures" / "kennwerte.png").exists()
    assert (tmp_path / "out" / "report" / "bib.bib").exists()


def test_strip_unused_icons(tmp_path):
    html = tmp_path / "r.html"
    html.write_text('<style>.bi-used::before { content: "\\f1"; }\n.bi-unused::before { content: "\\f2"; }\n'
                    '</style><i class="bi bi-used"></i>', encoding="utf-8")
    strip_unused_icons(html)
    text = html.read_text(encoding="utf-8")
    assert ".bi-used::before" in text and "bi-unused" not in text


def test_write_report_partial_settings(tmp_path):
    from imubalancepy.report import write_report
    res = pd.DataFrame({"recording": ["VP1_A", "VP2_A"], "participant": ["VP1", "VP2"], "condition": ["A", "A"],
                        "file": ["a.csv", "b.csv"], "n_interpolated": [0, 0], "n_interpolated_window": [0, 0],
                        "sensor_tilt_deg": [5.0, 6.0], "vertical_alignment": [-0.99, -0.99],
                        "heading_consistency": [0.99, 0.98], "exclude_suggested": [False, False],
                        "rms_2d": [0.1, 0.2], "rms_ml": [0.1, 0.1], "rms_ap": [0.1, 0.1],
                        "path_velocity_2d": [1.0, 1.1], "jerk": [1.0, 2.0], "rms_3d": [0.2, 0.3]})
    qmd = write_report(res, tmp_path / "rep", {"lowpass_hz": 5.0})
    assert "5" in qmd.read_text(encoding="utf-8")
