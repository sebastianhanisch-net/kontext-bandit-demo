"""Lineare Verfahren mit je Station eigener Ridge-Regression: LinUCB (Li, Chu, Langford, Schapire 2010, Algorithmus 1, „disjunkt“) und lineares Thompson Sampling.

    A_k = lambda·I + Summe phi phi^T,   b_k = Summe r·phi,   theta_k = A_k^{-1} b_k
    LinUCB:  Index = theta_k · phi + alpha · sqrt(phi^T A_k^{-1} phi)
    LinTS:   theta ~ theta_k + v · L z mit L L^T = A_k^{-1}

A_k^{-1} wird mit der Sherman-Morrison-Formel fortgeschrieben (nur die gezogene Station ändert sich). Die Funktionen kennen das Vehikel nicht: sie erhalten nur Merkmale phi."""

import numpy as np
from scipy.special import ndtri

import kbd_bandit as B
import kbd_constants as C
import kbd_rng as R

K = C.K


def ridge(phis: np.ndarray, rewards: np.ndarray, lam: float = C.LAMBDA):
    """Ridge-Schätzer aus allen Beobachtungen einer Station: (A^{-1}, theta). Für Handbeispiele und Gegenproben."""
    D = phis.shape[1]
    A = lam * np.eye(D) + phis.T @ phis
    Ainv = np.linalg.inv(A)
    return Ainv, Ainv @ (phis.T @ rewards)


def sherman_morrison(Ainv: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """(A + phi phi^T)^{-1} aus A^{-1}; Ainv (n, D, D), phi (n, D)."""
    Ap = np.einsum("sde,se->sd", Ainv, phi)
    den = 1.0 + np.einsum("sd,sd->s", Ap, phi)
    return Ainv - Ap[:, :, None] * Ap[:, None, :] / den[:, None, None]


class _Linear(B.Verfahren):
    def __init__(self, seed: int, laeufe: int, D: int, lam: float = C.LAMBDA):
        super().__init__(seed, laeufe)
        self.D = D
        self.Ainv = np.broadcast_to(np.eye(D) / lam, (laeufe, K, D, D)).copy()
        self.b = np.zeros((laeufe, K, D))
        self.theta = np.zeros((laeufe, K, D))
        self._phi = np.zeros((laeufe, D))

    def lerne(self, a: np.ndarray, r: np.ndarray) -> None:
        z = self.zeilen
        neu = sherman_morrison(self.Ainv[z, a], self._phi)
        self.Ainv[z, a] = neu
        self.b[z, a] += r[:, None] * self._phi
        self.theta[z, a] = np.einsum("sde,se->sd", neu, self.b[z, a])


class LinUCB(_Linear):
    def __init__(self, seed: int, laeufe: int, D: int, alpha: float, lam: float = C.LAMBDA):
        super().__init__(seed, laeufe, D, lam)
        self.alpha = alpha

    def indizes(self, phi: np.ndarray) -> np.ndarray:
        """phi (Läufe, D) -> (Läufe, K)."""
        schaetzung = np.einsum("skd,sd->sk", self.theta, phi)
        weite2 = np.einsum("skd,sd->sk", np.einsum("skde,se->skd", self.Ainv, phi), phi)
        return schaetzung + self.alpha * np.sqrt(np.maximum(weite2, 0.0))

    def waehle(self, i: int, t: int, ctx) -> np.ndarray:
        self._phi = ctx.phi_merkmale
        return B.argmax_zufall(self.indizes(self._phi), self._gleich[i])


class LinTS(_Linear):
    """Lineares Thompson Sampling: je Runde und Station eine Ziehung aus N(theta, v^2 A^{-1}). Die Cholesky-Zerlegung wird nur für die gezogene Station neu gerechnet."""

    def __init__(self, seed: int, laeufe: int, D: int, v: float, lam: float = C.LAMBDA):
        super().__init__(seed, laeufe, D, lam)
        self.v = v
        self.L = np.linalg.cholesky(self.Ainv + C.CHOL_AUFSCHLAG * np.eye(D))

    def bereite_vor(self, t: np.ndarray) -> None:
        super().bereite_vor(t)
        num = np.asarray(t, dtype=np.uint64)[:, None, None, None] * np.uint64(16) + np.arange(self.D, dtype=np.uint64)[None, None, None, :]
        u = R.uniform(self.seed, R.LINTS, self.zeilen[None, :, None, None], np.arange(K)[None, None, :, None], num)
        self._z = ndtri(u)

    def waehle(self, i: int, t: int, ctx) -> np.ndarray:
        self._phi = ctx.phi_merkmale
        theta = self.theta + self.v * np.einsum("skde,ske->skd", self.L, self._z[i])
        return B.argmax_zufall(np.einsum("skd,sd->sk", theta, self._phi), self._gleich[i])

    def lerne(self, a: np.ndarray, r: np.ndarray) -> None:
        super().lerne(a, r)
        z = self.zeilen
        M = self.Ainv[z, a]
        self.L[z, a] = np.linalg.cholesky(0.5 * (M + np.swapaxes(M, 1, 2)) + C.CHOL_AUFSCHLAG * np.eye(self.D))
