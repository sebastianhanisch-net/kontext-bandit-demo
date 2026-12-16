"""Kern gegen Handrechnung (Brüche, die Mini-Instanz aus conftest.py) und gegen den Skalar-Standard des Zufallsgenerators."""

import math
from fractions import Fraction as F

import numpy as np
import pytest

import kbd_bandit as B
import kbd_decompose as D
import kbd_linear as L
import kbd_rng as R


def _skalar_splitmix(state):
    """SplitMix64 nach der Referenz, Schritt für Schritt."""
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return state, z ^ (z >> 31)


@pytest.mark.parametrize("seed", [0, 1, 12345, 999999])
def test_vektor_zufall_gleich_dem_skalar_standard(seed):
    erwartet, state = [], seed
    for _ in range(50):
        state, aus = _skalar_splitmix(state)
        erwartet.append(aus)
    assert [int(v) for v in R.splitmix_u64(seed, np.arange(50))] == erwartet


def test_index_trennt_strom_lauf_arm_und_nummer():
    assert int(R.index(2, 3, 4, 5)) == (2 << 56) | (3 << 40) | (4 << 32) | 5
    u = R.uniform(1, 1, np.arange(4)[:, None], np.arange(3)[None, :], 0)
    assert u.shape == (4, 3) and len(np.unique(u)) == 12 and 0 < u.min() and u.max() < 1


def test_raten_der_handinstanz_als_bruch(hand):
    pa, pb = {1: F(4, 5), -1: F(2, 5)}, {1: F(1, 2), -1: F(3, 5)}
    orakel = F(1, 2) * max(pa[1], pb[1]) + F(1, 2) * max(pa[-1], pb[-1])
    fest = max(F(1, 2) * (pa[1] + pa[-1]), F(1, 2) * (pb[1] + pb[-1]))
    assert (orakel, fest, orakel - fest) == (F(7, 10), F(3, 5), F(1, 10))
    assert D.rate_fest(hand) == pytest.approx(float(F(1, 10)), abs=1e-12)
    assert 1000 * D.rate_fest(hand) == pytest.approx(100.0)                          # 1000 Runden: 100 entgangene Erfolge
    assert D.rate_gruppen(hand, np.array([0, 1])) == pytest.approx(0.0, abs=1e-12)    # Gruppen = Kontexte
    assert D.rate_gruppen(hand, np.array([0, 0])) == pytest.approx(0.1)               # eine Gruppe = beste feste Station


def test_ridge_schritt_der_handrechnung():
    """Station A einmal bei x = +1 mit Erfolg: A = [[2,1],[1,2]], A^-1 = 1/3·[[2,-1],[-1,2]], theta = (1/3, 1/3)."""
    Ainv, theta = L.ridge(np.array([[1.0, 1.0]]), np.array([1.0]))
    np.testing.assert_allclose(Ainv, np.array([[2.0, -1.0], [-1.0, 2.0]]) / 3.0, atol=1e-12)
    np.testing.assert_allclose(theta, [1 / 3, 1 / 3], atol=1e-12)
    sm = L.sherman_morrison(np.eye(2)[None], np.array([[1.0, 1.0]]))[0]
    np.testing.assert_allclose(sm, Ainv, atol=1e-12)


def test_linucb_index_der_handrechnung():
    """Nach dem einen Zug: Index A vormittags 2/3 + sqrt(2/3) = 1,4832, nachmittags 0 + sqrt(2) = 1,4142; Station B (nie gezogen) sqrt(2)."""
    verfahren = L.LinUCB(seed=1, laeufe=1, D=2, alpha=1.0)
    verfahren._phi = np.array([[1.0, 1.0]])
    verfahren.lerne(np.array([0]), np.array([1.0]))
    vormittags = verfahren.indizes(np.array([[1.0, 1.0]]))[0]
    nachmittags = verfahren.indizes(np.array([[-1.0, 1.0]]))[0]
    assert vormittags[0] == pytest.approx(2 / 3 + math.sqrt(2 / 3), abs=1e-12)
    assert round(float(vormittags[0]), 4) == 1.4832 and round(float(vormittags[1]), 4) == 1.4142
    assert nachmittags[0] == pytest.approx(math.sqrt(2), abs=1e-12) and nachmittags[1] == pytest.approx(math.sqrt(2), abs=1e-12)


def test_argmax_waehlt_das_maximum_und_bricht_gleichstaende_nach_der_zufallszahl():
    werte = np.array([[1.0, 2.0, 2.0 + 1e-15], [3.0, 1.0, 2.0], [np.inf, np.inf, 0.0]])
    u = np.array([[0.9, 0.5, 0.1], [0.0, 0.9, 0.9], [0.2, 0.8, 0.9]])
    assert B.argmax_zufall(werte, u).tolist() == [1, 0, 1]
    # nie „kleinster Index“: bei gleichen Werten entscheidet der Zufall gleichmäßig
    z = B.argmax_zufall(np.zeros((3000, 3)), R.uniform(3, 1, np.arange(3000)[:, None], np.arange(3)[None, :], 0))
    assert np.bincount(z, minlength=3).min() > 850
