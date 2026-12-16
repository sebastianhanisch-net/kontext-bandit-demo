"""JEDE Zahl aus README und App-Text wird hier über dieselben Funktionen nachgerechnet wie in der App.

Die Werte über alle Welten stammen aus der Tabelle kbd_tabelle.json (50 Läufe, T = 10 000, zwei Zufalls-Seeds); test_tabelle.py rechnet Stichproben davon nach.
Die Zahlen der Voreinstellungen sind die ersten 20 Läufe der Tabelle (test_tabelle.py belegt, dass die App dieselben Läufe rechnet)."""

import numpy as np
import pytest

import kbd_constants as C
import kbd_evaluation as ev

SEEDS = (C.SEED_DEFAULT, C.SEED_GEGENPROBE)
D2 = [i for i, w in enumerate(C.WELTEN) if w[0] == 2]
D5 = [i for i, w in enumerate(C.WELTEN) if w[0] == 5]


def aus(i, seed=1, **kw):
    return ev.zellen_auswertung(i, seed=seed, **kw)


def mittel(i, m, seed=1, T=C.TABELLE_T):
    return float(ev.zellen_regret(i, m, T, seed).mean())


def test_welten_und_urteile_der_tabelle():
    assert len(C.WELTEN) == 15 and len(D2) == 10 and len(D5) == 5
    urteile = [aus(i)["urteil"] for i in range(15)]
    assert urteile.count("lohnt") == 10 and urteile.count("gemischt") == 1 and urteile.count("lohnt nicht") == 4
    assert [i for i, u in enumerate(urteile) if u == "lohnt nicht"] == [0, 1, 10, 11] and [i for i, u in enumerate(urteile) if u == "gemischt"] == [7]
    urteile2 = [aus(i, 2)["urteil"] for i in range(15)]
    assert urteile2.count("lohnt") == 11 and urteile2.count("lohnt nicht") == 4 and urteile2[7] == "lohnt"
    assert [aus(i)["siege"] for i in (2, 7)] == [46, 42] and [aus(i, 2)["siege"] for i in (2, 7)] == [49, 47]
    assert [aus(i)["siege"] for i in range(15)] == [8, 7, 46, 50, 50, 50, 50, 42, 49, 50, 0, 1, 50, 50, 50]


# README-Tabelle: (Thompson, Zerlegung G = 5, LinUCB, lineares Thompson) als Mittel bei Zufalls-Seed 1
TABELLE_README = {
    0: (68.5, 251.0, 115.1, 170.8), 1: (74.3, 231.8, 121.2, 158.6), 2: (278.5, 236.1, 122.2, 145.6), 3: (956.5, 262.8, 109.5, 126.8),
    4: (2429, 293.2, 59.1, 92.7), 5: (771.5, 250.6, 116.0, 152.7), 6: (1543, 274.1, 100.4, 128.0), 7: (274.0, 194.1, 123.8, 137.7),
    8: (920.1, 213.4, 89.2, 126.8), 9: (1226, 232.9, 80.4, 126.2), 10: (68.5, 242.2, 244.7, 254.3), 11: (106.9, 278.2, 198.8, 217.3),
    12: (442.9, 503.5, 165.4, 212.6), 13: (1369, 960.1, 108.0, 171.2), 14: (1012, 623.2, 161.4, 219.7),
}


@pytest.mark.parametrize("i", range(15))
def test_zellen_der_readme_tabelle(i):
    for m, soll in zip(("thompson", "z5", "linucb10", "lints05"), TABELLE_README[i]):
        ist = mittel(i, m)
        assert ev.zahl(ist) == ev.zahl(soll), (i, m, ist)


def test_was_die_beste_feste_station_verschenkt():
    soll = (0, 0, 203, 877, 2355, 771, 1543, 201, 846, 1135, 0, 36, 373, 1301, 1006)
    assert tuple(round(aus(i)["raten"]["fest"] * C.TABELLE_T) for i in range(15)) == soll


def test_gegenfall_mit_gleicher_regel():
    assert [round(mittel(i, "lints05") / mittel(i, "thompson"), 2) for i in (0, 10)] == [2.49, 3.71]
    assert [round(mittel(i, "lints05", 2) / mittel(i, "thompson", 2), 2) for i in (0, 10)] == [2.08, 3.25]


def test_gegenfall_faktoren_beider_seeds():
    f = lambda i, m, s: mittel(i, m, s) / mittel(i, "thompson", s)
    assert [round(f(0, "linucb10", s), 2) for s in SEEDS] == [1.68, 1.42]
    assert [round(f(10, "linucb10", s), 2) for s in SEEDS] == [3.57, 3.08]
    assert [round(f(0, "z5", s), 2) for s in SEEDS] == [3.66, 3.25]
    assert [round(f(10, "z5", s), 2) for s in SEEDS] == [3.53, 3.29]
    assert [round(f(0, "linucb05", s), 2) for s in SEEDS] == [1.95, 2.16] and [round(f(10, "linucb05", s), 2) for s in SEEDS] == [2.55, 2.08]
    assert [(aus(0, s)["siege"], aus(10, s)["siege"]) for s in SEEDS] == [(8, 0), (12, 2)]


def test_faustregel_in_den_neun_gleichverteilten_welten_mit_vorsprung():
    neun = [i for i, w in enumerate(C.WELTEN) if w[1] == "uni" and w[3] == 0.1]
    assert len(neun) == 9 and sum(C.WELTEN[i][2] > 0 for i in neun) == 7          # die zwei Welten mit s = 0 liefern die Schwelle selbst
    for seed, (k2, k5) in zip(SEEDS, ((47, 176), (33, 166))):
        assert round(ev.mehrkosten_ohne_kontext(2, seed=seed)) == k2 and round(ev.mehrkosten_ohne_kontext(5, seed=seed)) == k5
        for i in neun:
            d = C.WELTEN[i][0]
            regel = aus(i, seed)["raten"]["fest"] * C.TABELLE_T > ev.mehrkosten_ohne_kontext(d, seed=seed)
            assert regel == (mittel(i, "linucb10", seed) < mittel(i, "thompson", seed)), (i, seed)
    assert sum(mittel(i, "linucb10") < mittel(i, "thompson") for i in neun) == 5


def _mit_vorsprung(seed):
    return [i for i in range(15) if aus(i, seed)["anteile"][5]["ok"]]


def test_zerlegung_in_den_welten_mit_vorsprung():
    for seed, (lo, hi) in zip(SEEDS, ((27, 90), (35, 90))):
        vor = _mit_vorsprung(seed)
        assert vor == [2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14]
        d2 = [round(100 * aus(i, seed)["anteile"][5]["anteil"]) for i in vor if C.WELTEN[i][0] == 2]
        assert len(d2) == 8 and (min(d2), max(d2)) == (lo, hi)
    d5 = {i: {G: round(100 * aus(i)["anteile"][G]["anteil"]) for G in (5, 12)} for i in (12, 13, 14)}
    assert d5[12] == {5: -22, 12: -31} and d5[13] == {5: 32, 12: 44} and d5[14] == {5: 46, 12: 49}
    assert max(aus(i)["anteile"][G]["anteil"] for i in (13, 14) for G in C.G_WERTE) <= 0.50 + 0.005
    for seed, (wert, se) in zip(SEEDS, ((-22, 5), (-18, 4))):
        a = aus(12, seed)["anteile"][5]
        assert (round(100 * a["anteil"]), round(100 * a["se"])) == (wert, se) and a["anteil"] < -C.NAHE_SE * a["se"]
    w = aus(2)["anteile"]
    assert (round(100 * w[5]["anteil"]), round(100 * w[5]["se"])) == (27, 7) and (round(100 * w[12]["anteil"]), round(100 * w[12]["se"])) == (-30, 12)
    assert [round(100 * aus(4)["anteile"][G]["anteil"]) for G in (5, 8, 12)] == [90, 93, 93]


def test_kernsatz_der_readme():
    """Fünf Welten, in denen die Zerlegung G = 5 mehr Regret hat als gar kein Kontext (vier davon ohne „lohnt“ für LinUCB), und die Lage von LinUCB in allen fünfzehn Welten."""
    for seed in SEEDS:
        schlechter = [i for i in range(15) if mittel(i, "z5", seed) > mittel(i, "thompson", seed)]
        assert schlechter == [0, 1, 10, 11, 12]
        assert sum(aus(i, seed)["urteil"] == "lohnt nicht" for i in schlechter) == 4
        for i, w in enumerate(C.WELTEN):
            regel = aus(i, seed)["raten"]["fest"] * C.TABELLE_T > ev.mehrkosten_ohne_kontext(w[0], seed=seed)
            assert regel == (mittel(i, "linucb10", seed) < mittel(i, "thompson", seed)), (i, seed)
    assert C.WELTEN[7] == (2, "spitzen", 0.1, 0.1) and aus(7)["urteil"] == "gemischt"


def test_urteil_mit_20_laeufen_kann_abweichen():
    lin, th = ev.zellen_regret(2, "linucb10")[:20], ev.zellen_regret(2, "thompson")[:20]
    assert C.WELTEN[2] == (2, "uni", 0.1, 0.1) and ev.siege(lin, th) == 17 and ev.urteil_lohnt(17, 20) == "gemischt" and aus(2)["urteil"] == "lohnt"


def test_raten_der_readme():
    r = aus(3)["raten"]
    assert [round(r["fest"], 4), round(r[5], 4), round(r[12], 4)] == [0.0877, 0.0085, 0.0017]
    r = aus(12)["raten"]
    assert [round(r["fest"], 4), round(r[5], 4), round(r[12], 4)] == [0.0373, 0.0296, 0.0203]


def test_vorn_schon_bei_500_runden():
    for seed in SEEDS:
        vorn = [i for i in range(15) if mittel(i, "linucb10", seed) < mittel(i, "thompson", seed)]
        assert len(vorn) == 11
        assert all(mittel(i, "linucb10", seed, 500) < mittel(i, "thompson", seed, 500) for i in vorn)


def test_alpha_halb_streut_mehr_und_liegt_meist_hoeher():
    for seed, hoeher in zip(SEEDS, (13, 12)):
        se = lambda i, m: ev.mittel_se(ev.zellen_regret(i, m, seed=seed))[1]
        assert sum(se(i, "linucb05") > se(i, "linucb10") for i in range(15)) == 15
        assert sum(mittel(i, "linucb05", seed) > mittel(i, "linucb10", seed) for i in range(15)) == hoeher


def test_ignorierer_und_gruppen_mit_ucb1():
    for seed in SEEDS:
        assert min(mittel(i, "ucb1", seed) / mittel(i, "thompson", seed) for i in range(15)) > 0.999
        assert sum(mittel(i, "zucb5", seed) > mittel(i, "z5", seed) for i in range(15)) == 15


def test_lineares_thompson_gegen_linucb():
    assert [sum(mittel(i, "linucb10", s) <= mittel(i, "lints05", s) for i in range(15)) for s in SEEDS] == [15, 14]


def test_zahlen_der_voreinstellungen_sind_die_ersten_20_laeufe():
    def vorn(i):
        R = {m: ev.zellen_regret(i, m)[:20] for m in ("thompson", "z5", "linucb10")}
        return R, ev.siege(R["linucb10"], R["thompson"]), ev.anteil_zerlegung(R["thompson"], R["z5"], R["linucb10"])

    R, s, a = vorn(3)
    assert (ev.zahl(R["linucb10"].mean()), ev.zahl(R["thompson"].mean()), s, round(100 * a["anteil"])) == ("124,5", "900,5", 20, 83)
    R, s, _ = vorn(0)
    assert (ev.zahl(R["linucb10"].mean()), ev.zahl(R["thompson"].mean()), s) == ("129,6", "75,1", 5)
    R, s, a = vorn(4)
    assert (ev.zahl(R["thompson"].mean()), ev.zahl(R["linucb10"].mean()), s, round(100 * a["anteil"])) == ("2.303", "49,0", 20, 91)
    R, s, a = vorn(9)
    assert (ev.zahl(R["linucb10"].mean()), ev.zahl(R["thompson"].mean()), s, round(100 * a["anteil"])) == ("85,2", "1.151", 20, 87)
    R, s, a = vorn(13)
    assert s == 20 and round(100 * a["anteil"]) == 29
    R, s, _ = vorn(12)
    assert s == 20
    texte = C.PRESET_HELP
    assert "124,5 gegen 900,5" in texte["Standardfall: Tageszeit ändert die Rangfolge"] and "83 %" in texte["Standardfall: Tageszeit ändert die Rangfolge"]
    assert "129,6 gegen 75,1" in texte["Gegenfall: Kontext ändert nichts"] and "5 von 20" in texte["Gegenfall: Kontext ändert nichts"]
    assert "2303" in texte["Starker Kontext"] and "49,0" in texte["Starker Kontext"] and "91 %" in texte["Starker Kontext"]
    assert "85,2 gegen 1151" in texte["Stoßzeiten"] and "allen 20" in texte["Stoßzeiten"] and "29 %" in texte["Fünf Merkmale: Zerlegung holt wenig"]


def test_literatur_tabelle_1_von_li_und_kollegen_eigene_rechnung():
    """Relative Klickraten aus Tabelle 1 (100 % Daten, Einsatzbucket), zitiert aus QUELLEN-01 (gelesen): Prozentwerte sind eigene Rechnung."""
    eps_greedy, ucb_ohne, ucb_seg, linucb = 1.596, 1.594, 1.781, 1.795
    assert round(100 * (linucb / eps_greedy - 1), 1) == 12.5
    assert round(100 * (linucb / ucb_ohne - 1), 1) == 12.6
    assert round(100 * (linucb / ucb_seg - 1), 1) == 0.8


def test_stosszeiten_und_die_lage_der_gruppen():
    assert C.GIPFEL_ANTEIL == 0.4 and C.GIPFEL_SIGMA == 0.35 and round(C.GIPFEL_SIGMA / (2 * np.pi) * 24, 1) == 1.3
    assert [24 / G for G in (2, 5)] == [12.0, 4.8]
