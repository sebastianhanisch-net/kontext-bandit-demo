"""Orakel: anderer Rechenweg als die Demo. Die vektorisierten Verfahren gegen eine einfache Schleife je Lauf (Ridge-Inverse jedes Mal direkt mit numpy, Beta-Quantil über
scipy.stats), die Raten gegen Monte Carlo und gegen Aufzählung."""

import numpy as np
import pytest
from scipy.stats import beta, norm

import kbd_algorithms as A
import kbd_bandit as B
import kbd_constants as C
import kbd_context as X
import kbd_decompose as D
import kbd_rng as R

RUNDEN = 250


def _referenz_linear(inst, lauf, T, seed, alpha=None, v=None):
    """LinUCB (alpha) bzw. lineares Thompson (v) je Station mit direkt invertierter Ridge-Matrix, ohne Fortschreibung. Rückgabe: Wahlen, Regret."""
    d = inst.welt.d
    D_ = d + 1
    As = [np.eye(D_) for _ in range(C.K)]
    bs = [np.zeros(D_) for _ in range(C.K)]
    wahlen, regret = [], 0.0
    for t in range(T):
        x = X.kontexte(inst.welt, seed, inst.laeufe, np.array([t]))[0][0]
        u = X.ergebnis_zahlen(seed, inst.laeufe, np.array([t]))[0]
        phi = np.append(x[lauf], 1.0)
        werte = np.zeros(C.K)
        for k in range(C.K):
            inv = np.linalg.inv(As[k])
            theta = inv @ bs[k]
            if alpha is not None:
                werte[k] = theta @ phi + alpha * np.sqrt(phi @ inv @ phi)
            else:
                chol = np.linalg.cholesky(0.5 * (inv + inv.T) + C.CHOL_AUFSCHLAG * np.eye(D_))
                z = norm.ppf([R.uniform(seed, R.LINTS, lauf, k, t * 16 + j) for j in range(D_)])
                werte[k] = (theta + v * chol @ z) @ phi
        tie = [R.uniform(seed, R.GLEICHSTAND, lauf, k, t) for k in range(C.K)]
        a = max((k for k in range(C.K) if werte[k] >= werte.max() - C.GLEICH_TOL), key=lambda k: tie[k])
        p = inst.mu[lauf] + inst.welt.s * inst.W[lauf] @ x[lauf]
        r = float(u[lauf] < p[a])
        As[a] += np.outer(phi, phi)
        bs[a] += r * phi
        wahlen.append(a)
        regret += p.max() - p[a]
    return np.array(wahlen), regret


@pytest.mark.parametrize("welt_i", [3, 12])
def test_linucb_vektorisiert_gleich_der_schleife(welt_i):
    welt = X.Welt(*C.WELTEN[welt_i])
    inst = X.baue_instanzen(welt, 3, 5)
    lauf = A.simuliere(inst, "linucb10", RUNDEN, mit_wahlen=True, block=64)
    for r in range(3):
        wahlen, regret = _referenz_linear(inst, r, RUNDEN, 5, alpha=1.0)
        assert lauf.wahlen[:, r].tolist() == wahlen.tolist()
        assert float(lauf.regret[-1, r]) == pytest.approx(regret, abs=1e-9)


def test_lineares_thompson_vektorisiert_gleich_der_schleife():
    welt = X.Welt(*C.WELTEN[3])
    inst = X.baue_instanzen(welt, 2, 7)
    lauf = A.simuliere(inst, "lints05", 150, mit_wahlen=True, block=64)
    for r in range(2):
        wahlen, regret = _referenz_linear(inst, r, 150, 7, v=C.LINTS_V)
        assert (lauf.wahlen[:, r] == wahlen).mean() >= 0.98                 # Cholesky-Rundung darf eine knappe Wahl kippen
        assert float(lauf.regret[-1, r]) == pytest.approx(regret, abs=1.0)


@pytest.mark.parametrize("methode", ["thompson", "z5"])
def test_thompson_je_gruppe_gleich_der_schleife(methode):
    welt = X.Welt(*C.WELTEN[3])
    inst = X.baue_instanzen(welt, 2, 9)
    G = A.gruppen_zahl(methode)
    lauf = A.simuliere(inst, methode, 200, mit_wahlen=True)
    for r in range(2):
        zaehler = {}
        for t in range(200):
            x, phi = X.kontexte(welt, 9, 2, np.array([t]))
            u = X.ergebnis_zahlen(9, 2, np.array([t]))[0]
            g = min(int(phi[0, r] / (2 * np.pi) * G), G - 1) if G > 1 else 0
            S, N = zaehler.setdefault(g, [np.zeros(C.K), np.zeros(C.K)])
            werte = beta.ppf([R.uniform(9, R.THOMPSON, r, k, t) for k in range(C.K)], 1 + S, 1 + N - S)
            a = int(np.argmax(werte))
            assert a == lauf.wahlen[t, r], (methode, r, t)
            p = inst.mu[r] + welt.s * inst.W[r] @ x[0, r]
            S[a] += float(u[r] < p[a])
            N[a] += 1


def test_sherman_morrison_nach_200_zuegen_gleich_der_direkten_inverse():
    import kbd_linear as L

    zahlen = R.uniform(4, 1, np.arange(200)[:, None], 0, np.arange(6)[None, :]) - 0.5
    Ainv = np.eye(6)[None]
    M = np.eye(6)
    for phi in zahlen:
        Ainv = L.sherman_morrison(Ainv, phi[None])
        M = M + np.outer(phi, phi)
    np.testing.assert_allclose(Ainv[0], np.linalg.inv(M), atol=1e-9)


@pytest.mark.parametrize("welt_i", [2, 3, 8, 9])
def test_raten_tageszeit_gegen_monte_carlo(welt_i):
    """Quadratur auf dem Winkelraster gegen 400 000 gezogene Kontexte (anderer Weg, gleiche Verteilung)."""
    welt = X.Welt(*C.WELTEN[welt_i])
    inst = X.baue_instanzen(welt, 2, 3)
    quadratur = D.raten(inst, Gs=(5,))
    for lauf in range(2):
        x, phi = X.kontexte(welt, 3, 400, np.arange(1000))
        x, phi = x.reshape(-1, 2), phi.reshape(-1)
        P = inst.probs_punkte(lauf, x)
        g = np.minimum((phi / (2 * np.pi) * 5).astype(int), 4)
        assert quadratur["fest"][lauf] == pytest.approx(D.rate_fest(P), abs=0.002)
        assert quadratur[5][lauf] == pytest.approx(D.rate_gruppen(P, g), abs=0.002)


def test_rate_gruppen_gegen_aufzaehlung():
    rng = R.uniform(8, 1, np.arange(40)[:, None], np.arange(3)[None, :], 0)
    g = (R.uniform(8, 2, np.arange(40), 0, 0) * 4).astype(int)
    w = R.uniform(8, 3, np.arange(40), 0, 0)
    w = w / w.sum()
    orakel = sum(w[n] * max(rng[n]) for n in range(40))
    gewonnen = sum(max(sum(w[n] * rng[n, k] for n in range(40) if g[n] == gg) for k in range(3)) for gg in set(g.tolist()))
    assert D.rate_gruppen(rng, g, w) == pytest.approx(orakel - gewonnen, abs=1e-12)


def test_raten_fuenf_merkmale_stabil_bei_mehr_punkten():
    welt = X.Welt(*C.WELTEN[12])
    inst = X.baue_instanzen(welt, 4, 1)
    grob = D.raten(inst, Gs=(5,), n=20000)
    fein = D.raten(inst, Gs=(5,), n=200000)
    np.testing.assert_allclose(grob["fest"], fein["fest"], atol=0.002)
    np.testing.assert_allclose(grob[5], fein[5], atol=0.002)


def test_voronoi_zuordnung_ist_das_naechste_zentrum():
    welt = X.Welt(*C.WELTEN[12])
    cent = X.zentren(welt, 2, 3, 12)
    x = X.kontexte(welt, 2, 3, np.arange(50))[0]
    for t in range(50):
        g = X.gruppen(x[t], None, 12, cent)
        for s in range(3):
            assert g[s] == int(np.argmin(np.linalg.norm(cent[s] - x[t, s], axis=1)))


def test_ucb1_gleich_der_schleife():
    welt = X.Welt(*C.WELTEN[3])
    inst = X.baue_instanzen(welt, 2, 11)
    lauf = A.simuliere(inst, "ucb1", 200, mit_wahlen=True)
    for r in range(2):
        S, N = np.zeros(C.K), np.zeros(C.K)
        for t in range(200):
            x = X.kontexte(welt, 11, 2, np.array([t]))[0][0, r]
            u = X.ergebnis_zahlen(11, 2, np.array([t]))[0, r]
            werte = np.array([np.inf if N[k] == 0 else S[k] / N[k] + np.sqrt(2 * np.log(max(t, 1)) / N[k]) for k in range(C.K)])
            kandidaten = [k for k in range(C.K) if werte[k] >= werte.max() - C.GLEICH_TOL]
            a = max(kandidaten, key=lambda k: R.uniform(11, R.GLEICHSTAND, r, k, t))
            assert a == lauf.wahlen[t, r], (r, t)
            p = inst.mu[r] + welt.s * inst.W[r] @ x
            S[a] += float(u < p[a])
            N[a] += 1
