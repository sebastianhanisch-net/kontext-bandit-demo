"""Randfälle: ein Lauf, sehr kurze Horizonte, Welten ohne Kontextwirkung, Gleichstände."""

import numpy as np
import pytest

import kbd_algorithms as A
import kbd_constants as C
import kbd_context as X
import kbd_decompose as D
import kbd_evaluation as ev
from kbd_bandit import argmax_zufall
from kbd_rng import GLEICHSTAND, uniform


@pytest.mark.parametrize("welt_i", [0, 10])
@pytest.mark.parametrize("methode", ["thompson", "ucb1", "z2", "z12", "linucb10", "linucb05", "lints05"])
def test_ein_lauf_und_eine_runde(welt_i, methode):
    inst = X.baue_instanzen(X.Welt(*C.WELTEN[welt_i]), 1, 1)
    lauf = A.simuliere(inst, methode, 1, mit_wahlen=True)
    assert lauf.regret.shape == (1, 1) and lauf.wahlen.shape == (1, 1) and lauf.regret[0, 0] >= -1e-12 and 0 <= lauf.wahlen[0, 0] < C.K


def test_ohne_kontextwirkung_ist_die_rate_der_festen_station_null():
    for d in (2, 5):
        inst = X.baue_instanzen(X.Welt(d, "uni", 0.0, 0.1), 4, 1)
        r = D.raten(inst)
        np.testing.assert_allclose(r["fest"], 0.0, atol=1e-9)
        for G in C.G_WERTE:
            np.testing.assert_allclose(r[G], 0.0, atol=1e-9)


def test_schwacher_kontext_aendert_die_rangfolge_nicht():
    """Bei s <= delta / 2 bleibt Station A überall die beste."""
    inst = X.baue_instanzen(X.Welt(2, "uni", 0.05, 0.1), 30, 1)
    np.testing.assert_allclose(D.raten(inst, Gs=())["fest"], 0.0, atol=1e-9)


def test_wahrscheinlichkeiten_liegen_im_intervall():
    for w in C.WELTEN:
        inst = X.baue_instanzen(X.Welt(*w), 10, 2)
        x, _ = X.kontexte(inst.welt, 2, 10, np.arange(200))
        for r in range(10):
            p = inst.probs_punkte(r, x[:, r, :])
            assert p.min() >= 0.0 and p.max() <= 1.0, w


def test_gleichstand_wird_zufaellig_aufgeloest():
    """Die Stationen 0, 1 und 3 liegen innerhalb der Toleranz gleich; gewählt wird die mit der größten Zufallszahl unter ihnen, jede etwa gleich oft."""
    werte = np.tile(np.array([1.0, 1.0 + 1e-14, 0.5, 1.0, 0.2]), (3000, 1))
    u = uniform(9, GLEICHSTAND, np.arange(3000)[:, None], np.arange(C.K)[None, :], 0)
    wahl = argmax_zufall(werte, u)
    zaehler = np.bincount(wahl, minlength=5)
    assert zaehler[2] == 0 and zaehler[4] == 0 and zaehler[[0, 1, 3]].min() > 900


def test_gruppen_ueber_die_tagesgrenze():
    x = np.array([[1.0, 0.0], [1.0, 0.0]])
    g = X.gruppen(x, np.array([0.0, 2.0 * np.pi - 1e-9]), 5, None)
    assert g.tolist() == [0, 4]


def test_tabelle_zu_unbekannter_marke_bricht_ab():
    with pytest.raises(ValueError):
        ev.zellen_regret(0, "thompson", T=1234)
