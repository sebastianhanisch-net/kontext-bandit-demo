"""Verdikte (reine Funktionen): jeder Zweig mit handgesetzten Werten, Schwellen ganzzahlig."""

import numpy as np
import pytest

import kbd_constants as C
import kbd_evaluation as ev


def test_urteil_schwellen():
    assert ev.urteil_lohnt(18, 20) == "lohnt" and ev.urteil_lohnt(17, 20) == "gemischt"
    assert ev.urteil_lohnt(10, 20) == "lohnt nicht" and ev.urteil_lohnt(11, 20) == "gemischt"
    assert ev.urteil_lohnt(45, 50) == "lohnt" and ev.urteil_lohnt(44, 50) == "gemischt" and ev.urteil_lohnt(25, 50) == "lohnt nicht"
    assert ev.urteil_lohnt(5, 5) == "lohnt" and ev.urteil_lohnt(4, 5) == "gemischt" and ev.urteil_lohnt(0, 5) == "lohnt nicht"


def test_verdict_lohnt_je_urteil():
    art, text = ev.verdict_lohnt(20, 20, 124.5, 900.5, 10000, 0.0877)
    assert art == "success" and "20 von 20" in text and "124,5" in text and "900,5" in text and "877" in text and "10.000" in text
    art, text = ev.verdict_lohnt(20, 20, 10.0, 20.0, 500, 0.001)
    assert art == "success" and "weniger als einen Erfolg" in text
    art, text = ev.verdict_lohnt(5, 20, 129.6, 75.1, 10000, 0.01)
    assert art == "warning" and "lohnt sich hier nicht" in text and "Lernen kostet" in text and "nie" not in text
    art, text = ev.verdict_lohnt(5, 20, 70.0, 75.0, 10000, 0.01)
    assert art == "warning" and "Im Mittel liegt LinUCB zwar vorn" in text
    art, text = ev.verdict_lohnt(16, 20, 100.0, 120.0, 500, 0.02)
    assert art == "info" and "Gemischt" in text and "16 von 20" in text and "nie" not in text


@pytest.mark.parametrize("siege,lin,ign", [(5, 32.3, 36.1), (4, 15.9, 33.1), (3, 40.0, 30.0), (0, 40.0, 30.0)])
def test_ohne_wechsel_der_besten_station_nie_lohnt_oder_gemischt(siege, lin, ign):
    """Kurze Läufe oder wenige Läufe: Auch wenn LinUCB in allen vorn liegt, lohnt sich der Kontext nicht, wenn er die beste Station nie ändert."""
    art, text = ev.verdict_lohnt(siege, 5, lin, ign, 500, 0.0)
    assert art == "warning" and "ändert die beste Station nie" in text and f"{siege} von 5" in text
    assert "lohnt sich in dieser Welt" not in text and "Gemischt" not in text and "verschenkt" not in text
    assert ("kommt hier nicht daher" in text) == (siege > 0)


def _info(anteil, se, ok=True, vor=100.0, vse=5.0):
    return {"ok": ok, "anteil": anteil, "se": se, "vorsprung": vor, "vorsprung_se": vse}


def _z(info, G=5, lin=124.5, ign=900.5, z=255.3, r_fest=0.05):
    return ev.verdict_zerlegung(info, G, lin, ign, z, r_fest)


def test_verdict_zerlegung_alle_zweige():
    art, text = _z(_info(0.83, 0.03))
    assert art == "success" and "mehr als die Hälfte" in text and "83 %" in text and "3 %" in text and "255,3" in text
    art, text = _z(_info(0.29, 0.04), lin=110.7, ign=1284.0, z=938.4)
    assert art == "info" and "weniger als die Hälfte" in text and "29 %" in text and "1.284" in text
    art, text = _z(_info(0.19, 0.17))
    assert art == "warning" and "nichts Messbares" in text
    art, text = _z(_info(-0.22, 0.05))
    assert art == "warning" and "schlechter als Ignorieren" in text and "-22 %" in text
    art, text = _z(_info(1.05, 0.01), G=8)
    assert art == "success" and "sogar vor LinUCB" in text
    art, text = _z(_info(float("nan"), float("nan"), ok=False, vor=-54.0, vse=27.0), lin=129.6, ign=75.1, z=256.6)
    assert art == "info" and "keinen Vorsprung" in text and "nan" not in text
    art, text = _z(_info(float("nan"), float("nan"), ok=False, vor=10.0, vse=20.0), lin=90.0, ign=100.0, z=95.0)
    assert art == "info" and "weniger als 3 Standardfehler" in text and "10,0 ± 20,0" in text and "nan" not in text


def test_verdict_zerlegung_nahe_an_den_schwellen():
    """Liegt 50 % oder 100 % innerhalb von zwei Standardfehlern, wird keine Seite behauptet."""
    art, text = _z(_info(0.80, 0.36))
    assert art == "info" and "nicht klar" in text and "mehr als die Hälfte des" not in text
    art, text = _z(_info(1.07, 0.34))
    assert "sogar vor LinUCB" not in text and "nicht klar" in text
    art, text = _z(_info(1.07, 0.05))
    assert art == "success" and "mehr als die Hälfte" in text and "sogar" not in text
    art, text = _z(_info(0.45, 0.10))
    assert art == "info" and "nicht klar" in text


def test_verdict_zerlegung_ohne_wechsel_der_besten_station():
    art, text = _z(_info(0.80, 0.05), lin=15.9, ign=33.1, z=20.0, r_fest=0.0)
    assert art == "info" and "ändert die beste Station nie" in text and "keinen Vorsprung" in text and "Hälfte" not in text


def test_anteil_zerlegung_von_hand():
    r_i, r_z, r_l = np.array([100.0, 100.0, 100.0, 100.0]), np.array([50.0, 60.0, 40.0, 50.0]), np.array([0.0, 0.0, 0.0, 0.0])
    a = ev.anteil_zerlegung(r_i, r_z, r_l)
    assert a["ok"] and a["anteil"] == pytest.approx(0.5) and a["vorsprung"] == 100.0 and a["vorsprung_se"] == 0.0
    # Delta-Methode: Reste 50, 40, 60, 50 minus 0,5 * 100 = 0, -10, 10, 0; Standardabweichung sqrt(200/3), geteilt durch sqrt(4) und durch 100
    assert a["se"] == pytest.approx(np.sqrt(200.0 / 3.0) / 2.0 / 100.0)
    assert not ev.anteil_zerlegung(r_l, r_z, r_i)["ok"]                                           # Vorsprung negativ
    knapp = ev.anteil_zerlegung(np.array([10.0, -8.0, 12.0, -9.0]), r_l, r_l)
    assert not knapp["ok"] and np.isnan(knapp["anteil"])                                          # kleiner als 3 Standardfehler


def test_zahlenformate_und_steigung():
    assert ev.zahl(3.14159) == "3,1" and ev.zahl(0.04, 1) == "0,0" and ev.zahl(-0.01) == "0,0" and ev.zahl(1234.6) == "1.235" and ev.zahl(10000, 0) == "10.000"
    assert ev.prozent(0.833) == "83 %" and ev.prozent(-0.22) == "-22 %" and ev.laeufe_text(1) == "1 Lauf"
    assert ev.siege([1, 2, 3], [2, 2, 2]) == 1
    marken = np.arange(100, 1001, 100)
    assert ev.spaete_steigung(marken, marken * 0.5, 1000) == pytest.approx(0.5)
    assert ev.spaete_steigung(np.array([500]), np.array([20.0]), 500) == pytest.approx(0.04)
