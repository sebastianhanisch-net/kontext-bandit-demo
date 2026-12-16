"""Die Raten der Zerlegung: wie viel Regret je Runde bleibt, wenn man je Gruppe die im Mittel beste Station kennt und nutzt? Das ist eine Eigenschaft der Welt, kein Ergebnis eines Lernverfahrens.

    r_fest = E[max_k p_k(x)] - max_k E[p_k(x)]                              (nur EINE Station für alle Kontexte)
    r_G    = E[max_k p_k(x)] - Summe_Gruppen P(Gruppe)·max_k E[p_k(x) | Gruppe]

d = 2: Erwartungen als Summe über ein feines Winkelraster mit der Dichte der Kontextverteilung (kein Zufall). d = 5: Stichprobe von N Kontexten."""

import numpy as np
from scipy.special import ndtri

import kbd_constants as C
import kbd_context as X
import kbd_rng as R


def rate_gruppen(P: np.ndarray, gruppe: np.ndarray, w: np.ndarray | None = None) -> float:
    """P (N, K) Wahrscheinlichkeiten je Kontext, gruppe (N,), w (N,) Gewichte (Summe 1, sonst gleich). Regret je Runde, wenn je Gruppe die beste Station gewählt wird."""
    P = np.asarray(P, dtype=float)
    w = np.full(len(P), 1.0 / len(P)) if w is None else np.asarray(w, dtype=float)
    orakel = float(w @ P.max(axis=1))
    gewonnen = 0.0
    for g in np.unique(gruppe):
        m = gruppe == g
        gewonnen += float((w[m] @ P[m]).max())
    return orakel - gewonnen


def rate_fest(P: np.ndarray, w: np.ndarray | None = None) -> float:
    """Regret je Runde der besten einzelnen Station."""
    return rate_gruppen(P, np.zeros(len(P), dtype=int), w)


def dichte_winkel(welt: X.Welt, phi: np.ndarray) -> np.ndarray:
    """Dichte der Winkel (je Einheit des Winkels) bei d = 2."""
    basis = np.full_like(phi, 1.0 / (2.0 * np.pi))
    if welt.dist == "uni":
        return basis
    spitze = np.zeros_like(phi)
    for mitte in X.GIPFEL:
        for k in (-2, -1, 0, 1, 2):
            z = (phi - mitte + 2.0 * np.pi * k) / C.GIPFEL_SIGMA
            spitze += C.GIPFEL_ANTEIL * np.exp(-0.5 * z * z) / (C.GIPFEL_SIGMA * np.sqrt(2.0 * np.pi))
    return spitze + (1.0 - 2.0 * C.GIPFEL_ANTEIL) * basis


def punkte(welt: X.Welt, seed: int, lauf: int, n: int = C.RATEN_PUNKTE):
    """Kontexte und Gewichte für die Erwartungen: (x (N, d), w (N,), phi oder None)."""
    if welt.d == 2:
        phi = (np.arange(C.RATEN_RASTER) + 0.5) * 2.0 * np.pi / C.RATEN_RASTER
        w = dichte_winkel(welt, phi)
        return np.stack([np.cos(phi), np.sin(phi)], axis=1), w / w.sum(), phi
    num = np.arange(n, dtype=np.uint64)[:, None] * np.uint64(16) + np.arange(welt.d, dtype=np.uint64)[None, :]
    x = X.einheit(ndtri(R.uniform(seed, R.RATEN, lauf, 0, num)))
    return x, np.full(n, 1.0 / n), None


def raten(inst: X.Instanzen, Gs=C.G_WERTE, n: int = C.RATEN_PUNKTE) -> dict:
    """{"fest": (Läufe,), G: (Läufe,) ...}: Regret-Raten je Lauf (jeder Lauf hat eine eigene Instanz)."""
    welt, S = inst.welt, inst.laeufe
    out = {"fest": np.zeros(S), **{G: np.zeros(S) for G in Gs}}
    x = w = phi = None
    cent = {G: X.zentren(welt, inst.seed, S, G) for G in Gs}
    for lauf in range(S):
        if welt.d != 2 or x is None:
            x, w, phi = punkte(welt, inst.seed, lauf, n)
        P = inst.probs_punkte(lauf, x)
        out["fest"][lauf] = rate_fest(P, w)
        for G in Gs:
            if welt.d == 2:
                g = np.minimum((phi / (2.0 * np.pi) * G).astype(np.int64), G - 1)
            else:
                g = np.argmax(x @ cent[G][lauf].T, axis=1)
            out[G][lauf] = rate_gruppen(P, g, w)
    return out
