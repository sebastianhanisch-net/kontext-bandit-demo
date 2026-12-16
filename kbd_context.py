"""Das Vehikel: fünf Ladestationen, deren Erfolgswahrscheinlichkeit von einem Kontext x abhängt (Tageszeit als Winkel, d = 2, bzw. fünf Merkmale, d = 5).

    p_k(x) = mu_k + s · <w_k, x>,   ||x|| = 1, ||w_k|| = 1,   mu_0 = 0,5 + delta (fester Vorsprung der Station A), sonst 0,5.

Jeder Lauf hat eigene Gewichte w_k. Der Kontext wird je Runde neu und unabhängig von den Wahlen gezogen. Dieses Modul kennt keine Lernverfahren: wer eine andere Abhängigkeit
(etwa eine nichtlineare) untersuchen will, ersetzt nur `Instanzen.probs`."""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri

import kbd_constants as C
import kbd_rng as R

K = C.K
GIPFEL = (8.0 / 24.0 * 2.0 * np.pi, 17.0 / 24.0 * 2.0 * np.pi)   # Stoßzeiten: 8 und 17 Uhr als Winkel


@dataclass(frozen=True)
class Welt:
    d: int            # 2 (Tageszeit) oder 5 (fünf Merkmale)
    dist: str         # "uni" (gleichverteilt) oder "spitzen" (Stoßzeiten, nur d = 2)
    s: float          # Stärke der Kontextabhängigkeit
    delta: float      # fester Vorsprung der Station A

    @property
    def name(self) -> str:
        return f"d{self.d}_{self.dist}_s{self.s:g}_delta{self.delta:g}"


@dataclass(frozen=True)
class Instanzen:
    welt: Welt
    seed: int
    W: np.ndarray     # (Läufe, K, d), Zeilen mit Norm 1
    mu: np.ndarray    # (Läufe, K)

    @property
    def laeufe(self) -> int:
        return self.W.shape[0]

    def probs(self, x: np.ndarray) -> np.ndarray:
        """x: (Läufe, d) -> Erfolgswahrscheinlichkeiten (Läufe, K)."""
        return self.mu + self.welt.s * np.einsum("skd,sd->sk", self.W, x)

    def probs_punkte(self, lauf: int, x: np.ndarray) -> np.ndarray:
        """Viele Kontexte für EINEN Lauf: x (N, d) -> (N, K)."""
        return self.mu[lauf][None, :] + self.welt.s * x @ self.W[lauf].T


def einheit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def features(x: np.ndarray) -> np.ndarray:
    """Merkmale des linearen Modells: (x, 1)."""
    return np.concatenate([x, np.ones((x.shape[0], 1))], axis=1)


def baue_instanzen(welt: Welt, laeufe: int, seed: int) -> Instanzen:
    run = np.arange(laeufe)[:, None, None]
    arm = np.arange(K)[None, :, None]
    num = np.arange(welt.d)[None, None, :]
    W = einheit(ndtri(R.uniform(seed, R.INSTANZ, run, arm, num)))
    mu = np.full((laeufe, K), 0.5)
    mu[:, 0] = 0.5 + welt.delta
    return Instanzen(welt, int(seed), W, mu)


def winkel(x: np.ndarray) -> np.ndarray:
    """Winkel in [0, 2 pi) eines 2-D-Kontexts."""
    return np.mod(np.arctan2(x[..., 1], x[..., 0]), 2.0 * np.pi)


def kontexte(welt: Welt, seed: int, laeufe: int, t: np.ndarray):
    """Kontexte der Runden t für alle Läufe. Rückgabe: x (len(t), Läufe, d), phi (len(t), Läufe) bei d = 2, sonst None."""
    run = np.arange(laeufe)[None, :]
    t = np.asarray(t, dtype=np.uint64)[:, None]
    if welt.d == 2:
        u = R.uniform(seed, R.KONTEXT, run, 0, t * np.uint64(16))
        if welt.dist == "uni":
            phi = 2.0 * np.pi * u
        else:
            v = R.uniform(seed, R.KONTEXT, run, 0, t * np.uint64(16) + np.uint64(1))
            a, b = C.GIPFEL_ANTEIL, 2.0 * C.GIPFEL_ANTEIL
            mitte = np.where(u < a, GIPFEL[0], GIPFEL[1])
            phi = np.where(u < b, mitte + C.GIPFEL_SIGMA * ndtri(v), 2.0 * np.pi * v)
            phi = np.mod(phi, 2.0 * np.pi)
        return np.stack([np.cos(phi), np.sin(phi)], axis=-1), phi
    zahlen = R.uniform(seed, R.KONTEXT, run[:, :, None], 0, t[:, :, None] * np.uint64(16) + np.arange(welt.d, dtype=np.uint64)[None, None, :])
    return einheit(ndtri(zahlen)), None


def ergebnis_zahlen(seed: int, laeufe: int, t: np.ndarray) -> np.ndarray:
    """Eine Zufallszahl je Runde und Lauf: die Station liefert Erfolg, wenn die Zahl kleiner als p ist (für alle Verfahren dieselbe Zahl)."""
    return R.uniform(seed, R.ERGEBNIS, np.arange(laeufe)[None, :], 0, np.asarray(t, dtype=np.uint64)[:, None])


def zentren(welt: Welt, seed: int, laeufe: int, G: int):
    """Voronoi-Mittelpunkte der Zerlegung bei d > 2: (Läufe, G, d) zufällige Einheitsvektoren; bei d = 2 werden gleich breite Sektoren benutzt (None)."""
    if welt.d == 2:
        return None
    run = np.arange(laeufe)[:, None, None]
    arm = np.arange(G)[None, :, None]
    num = np.uint64(G * 16) + np.arange(welt.d, dtype=np.uint64)[None, None, :]
    return einheit(ndtri(R.uniform(seed, R.ZENTREN, run, arm, num)))


def gruppen(x: np.ndarray, phi, G: int, cent) -> np.ndarray:
    """Gruppe je Lauf: d = 2 gleich breite Winkelsektoren ab 0 Uhr, sonst die nächstgelegene Voronoi-Zelle. x (Läufe, d), phi (Läufe,) oder None."""
    if cent is None:
        return np.minimum((phi / (2.0 * np.pi) * G).astype(np.int64), G - 1)
    return np.argmax(np.einsum("sd,sgd->sg", x, cent), axis=1)
