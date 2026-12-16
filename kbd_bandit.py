"""Verfahren ohne Modell: UCB1 (Auer, Cesa-Bianchi, Fischer 2002) und Thompson Sampling (Thompson 1933), je für sich oder einmal je Gruppe des Kontexts (Zerlegung).
Kopie der Rechenregeln aus der Demo „Bandits“ (bd_algorithms.py), hier über viele Läufe zugleich vektorisiert.

Ein Verfahren hat die Methoden `bereite_vor(t)` (Zufallszahlen für die Runden t), `waehle(i, t, ctx)` (Wahl je Lauf in der i-ten dieser Runden) und `lerne(a, r)`."""

import numpy as np
from scipy.special import betaincinv

import kbd_constants as C
import kbd_rng as R

K = C.K


def argmax_zufall(werte: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Index des größten Werts je Zeile; Werte innerhalb von GLEICH_TOL unter dem Maximum gelten als gleich und unter ihnen wird zufällig gewählt
    (die Station mit der größten Zahl aus dem Gleichstands-Strom). Nie „kleinster Index“: Station A trägt den Vorsprung."""
    hoch = werte.max(axis=1, keepdims=True)
    schluessel = np.where(werte >= hoch - C.GLEICH_TOL, u, -1.0)
    return schluessel.argmax(axis=1)


class Verfahren:
    """Gemeinsame Gleichstandsregel: je Runde und Station eine Zahl aus dem Gleichstands-Strom."""

    def __init__(self, seed: int, laeufe: int):
        self.seed = seed
        self.laeufe = laeufe
        self.zeilen = np.arange(laeufe)

    def zahlen(self, stream: int, t: np.ndarray) -> np.ndarray:
        """(len(t), Läufe, K) Gleichverteilte."""
        t = np.asarray(t, dtype=np.uint64)[:, None, None]
        return R.uniform(self.seed, stream, self.zeilen[None, :, None], np.arange(K)[None, None, :], t)

    def bereite_vor(self, t: np.ndarray) -> None:
        self._gleich = self.zahlen(R.GLEICHSTAND, t)


class UCB1(Verfahren):
    """Mittelwert + sqrt(2 ln t / n); eine nie gezogene Station gilt als unendlich gut. Ignoriert den Kontext."""

    def __init__(self, seed: int, laeufe: int):
        super().__init__(seed, laeufe)
        self.summe = np.zeros((laeufe, K))
        self.anzahl = np.zeros((laeufe, K))

    def waehle(self, i: int, t: int, ctx) -> np.ndarray:
        n = self.anzahl
        mittel = self.summe / np.maximum(n, 1.0)
        bonus = np.where(n > 0, np.sqrt(2.0 * np.log(max(t, 1)) / np.maximum(n, 1.0)), np.inf)
        return argmax_zufall(mittel + bonus, self._gleich[i])

    def lerne(self, a: np.ndarray, r: np.ndarray) -> None:
        self.summe[self.zeilen, a] += r
        self.anzahl[self.zeilen, a] += 1.0


class Thompson(Verfahren):
    """Eine Ziehung aus Beta(Erfolge + 1, Misserfolge + 1) je Station. `G > 1`: je Gruppe des Kontexts ein eigener Satz von Zählern (Zerlegung).
    `G = 1` ignoriert den Kontext."""

    def __init__(self, seed: int, laeufe: int, G: int = 1):
        super().__init__(seed, laeufe)
        self.G = G
        self.erfolg = np.zeros((laeufe, G, K))
        self.anzahl = np.zeros((laeufe, G, K))
        self._g = np.zeros(laeufe, dtype=np.int64)

    def bereite_vor(self, t: np.ndarray) -> None:
        super().bereite_vor(t)
        self._u = self.zahlen(R.THOMPSON, t)

    def waehle(self, i: int, t: int, ctx) -> np.ndarray:
        self._g = np.zeros(self.laeufe, dtype=np.int64) if self.G == 1 else ctx.gruppe(self.G)
        s = self.erfolg[self.zeilen, self._g]
        n = self.anzahl[self.zeilen, self._g]
        ziehung = betaincinv(1.0 + s, 1.0 + n - s, self._u[i])
        return argmax_zufall(ziehung, self._gleich[i])

    def lerne(self, a: np.ndarray, r: np.ndarray) -> None:
        self.erfolg[self.zeilen, self._g, a] += r
        self.anzahl[self.zeilen, self._g, a] += 1.0


class UCB1Gruppen(Verfahren):
    """UCB1 einmal je Gruppe, mit der Zahl der Runden dieser Gruppe im Bonus (nur für die Tabelle)."""

    def __init__(self, seed: int, laeufe: int, G: int):
        super().__init__(seed, laeufe)
        self.G = G
        self.summe = np.zeros((laeufe, G, K))
        self.anzahl = np.zeros((laeufe, G, K))
        self._g = np.zeros(laeufe, dtype=np.int64)

    def waehle(self, i: int, t: int, ctx) -> np.ndarray:
        self._g = ctx.gruppe(self.G)
        n = self.anzahl[self.zeilen, self._g]
        s = self.summe[self.zeilen, self._g]
        tg = n.sum(axis=1, keepdims=True)
        bonus = np.where(n > 0, np.sqrt(2.0 * np.log(np.maximum(tg, 1.0)) / np.maximum(n, 1.0)), np.inf)
        return argmax_zufall(s / np.maximum(n, 1.0) + bonus, self._gleich[i])

    def lerne(self, a: np.ndarray, r: np.ndarray) -> None:
        self.summe[self.zeilen, self._g, a] += r
        self.anzahl[self.zeilen, self._g, a] += 1.0
