"""Eigenschaften, die unabhängig von den Zahlen gelten müssen."""

import numpy as np
import pytest

import kbd_algorithms as A
import kbd_bandit as B
import kbd_constants as C
import kbd_context as X
import kbd_decompose as D


def welt(i):
    return X.Welt(*C.WELTEN[i])


def test_wahrscheinlichkeiten_liegen_in_null_eins_in_jeder_welt():
    for i in range(len(C.WELTEN)):
        w = welt(i)
        inst = X.baue_instanzen(w, 10, 4)
        assert np.allclose(np.linalg.norm(inst.W, axis=2), 1.0)
        x = X.kontexte(w, 4, 10, np.arange(300))[0]
        p = np.stack([inst.probs(x[t]) for t in range(300)])
        assert 0.0 <= p.min() and p.max() <= 1.0 + 1e-12 and np.allclose(np.linalg.norm(x, axis=2), 1.0)


def test_regret_ist_nicht_negativ_und_steigt_monoton():
    inst = X.baue_instanzen(welt(3), 5, 1)
    for m in ("ucb1", "thompson", "z5", "linucb10", "lints05", "zucb5"):
        lauf = A.simuliere(inst, m, 500)
        assert np.all(np.diff(lauf.regret, axis=0) >= -1e-9) and lauf.regret[0].min() >= -1e-9, m


def test_lauf_r_haengt_nicht_an_der_zahl_der_laeufe():
    """Zählerbasierter Zufall: die ersten drei Läufe von acht sind die drei Läufe."""
    for m in ("thompson", "z3", "linucb10"):
        a = A.simuliere(X.baue_instanzen(welt(3), 3, 2), m, 400, mit_wahlen=True)
        b = A.simuliere(X.baue_instanzen(welt(3), 8, 2), m, 400, mit_wahlen=True)
        assert np.array_equal(a.wahlen, b.wahlen[:, :3]), m
        np.testing.assert_allclose(a.regret, b.regret[:, :3], atol=1e-9)


def test_block_groesse_aendert_nichts():
    inst = X.baue_instanzen(welt(8), 4, 3)
    for m in ("thompson", "linucb05"):
        a = A.simuliere(inst, m, 300, mit_wahlen=True, block=7)
        b = A.simuliere(inst, m, 300, mit_wahlen=True, block=500)
        assert np.array_equal(a.wahlen, b.wahlen)


def test_zerlegung_mit_einer_gruppe_ist_thompson_ohne_kontext():
    inst = X.baue_instanzen(welt(3), 4, 1)
    a = A.simuliere(inst, "thompson", 300, mit_wahlen=True)
    b = A.simuliere(inst, "z1", 300, mit_wahlen=True)
    assert np.array_equal(a.wahlen, b.wahlen)


def test_zerlegung_je_kontext_ist_ein_bandit_je_kontext():
    """Gruppen = Kontexte: das gruppierte Verfahren entscheidet in jedem Kontext so wie ein eigener Bandit, der nur diese Runden sieht."""

    class Ctx:
        g = None

        def gruppe(self, G):
            return Ctx.g

    seed, T, S = 6, 200, 3
    gemeinsam = B.Thompson(seed, S, 2)
    getrennt = {0: B.Thompson(seed, S, 1), 1: B.Thompson(seed, S, 1)}
    kontext = (X.ergebnis_zahlen(99, S, np.arange(T)) < 0.5).astype(int)
    erfolg = X.ergebnis_zahlen(seed, S, np.arange(T))
    for v in (gemeinsam, *getrennt.values()):
        v.bereite_vor(np.arange(T))
    for t in range(T):
        Ctx.g = kontext[t]
        a = gemeinsam.waehle(t, t, Ctx())
        b = np.empty(S, dtype=int)
        for g in (0, 1):
            Ctx.g = np.zeros(S, dtype=int)
            bg = getrennt[g].waehle(t, t, Ctx())
            b[kontext[t] == g] = bg[kontext[t] == g]
        assert np.array_equal(a, b), t
        r = (erfolg[t] < 0.5).astype(float)
        Ctx.g = kontext[t]
        gemeinsam._g = kontext[t]
        gemeinsam.lerne(a, r)
        for g in (0, 1):
            m = kontext[t] == g
            getrennt[g].erfolg[np.arange(S)[m], 0, a[m]] += r[m]
            getrennt[g].anzahl[np.arange(S)[m], 0, a[m]] += 1


def test_ohne_kontextwirkung_kostet_die_beste_feste_station_nichts():
    for i in (0, 10):
        r = D.raten(X.baue_instanzen(welt(i), 5, 1), Gs=(3,))
        np.testing.assert_allclose(r["fest"], 0.0, atol=1e-12)
        np.testing.assert_allclose(r[3], 0.0, atol=1e-12)


def test_kleiner_kontext_kippt_die_rangfolge_nicht():
    """s <= delta/2 (hier 0,05 bei delta = 0,1): Station A bleibt für jeden Kontext die beste."""
    r = D.raten(X.baue_instanzen(welt(1), 20, 1), Gs=(5,))
    np.testing.assert_allclose(r["fest"], 0.0, atol=1e-12)


def test_kontextverteilung_aendert_nur_die_raten_nicht_die_instanz():
    a, b = X.baue_instanzen(welt(3), 5, 1), X.baue_instanzen(welt(8), 5, 1)
    assert np.array_equal(a.W, b.W) and np.array_equal(a.mu, b.mu)


def test_stosszeiten_haeufen_die_runden_um_8_und_17_uhr():
    w = welt(8)
    phi = X.kontexte(w, 1, 40, np.arange(2000))[1] / (2 * np.pi) * 24
    nahe = ((np.abs(phi - 8) < 2) | (np.abs(phi - 17) < 2)).mean()
    gleich = ((np.abs(X.kontexte(welt(3), 1, 40, np.arange(2000))[1] / (2 * np.pi) * 24 - 8) < 2)).mean() * 2
    assert nahe > 0.6 and gleich == pytest.approx(1 / 3, abs=0.02)


def test_raten_werden_mit_mehr_gruppen_nicht_groesser_wenn_die_gruppen_verfeinern():
    """Tageszeit: 4 Sektoren verfeinern 2, 12 verfeinern 3 (verschachtelte Sektorgrenzen); dann kann die Rate nur sinken."""
    inst = X.baue_instanzen(welt(3), 10, 2)
    r = D.raten(inst, Gs=(2, 3, 4, 12))
    assert np.all(r[4] <= r[2] + 1e-12) and np.all(r[12] <= r[3] + 1e-12) and np.all(r[2] <= r["fest"] + 1e-12)
