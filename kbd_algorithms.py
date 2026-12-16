"""Die Schleife: Vehikel und Verfahren zusammen. Alle Verfahren sehen dieselben Kontexte und dieselben Ergebniszahlen (gekoppelte Läufe).

Regret je Runde = max_k p_k(x_t) - p_{a_t}(x_t) (Pseudo-Regret gegen die beste Station je Kontext). Er ist nur aussagekräftig, weil die Wahlen die späteren Kontexte nicht beeinflussen."""

from dataclasses import dataclass

import numpy as np

import kbd_bandit as B
import kbd_constants as C
import kbd_context as X
import kbd_linear as L

# Verfahren als Schlüssel: "ucb1", "thompson", "z<G>" (Thompson je Gruppe), "zucb<G>" (UCB1 je Gruppe), "linucb<alpha*10>", "lints<v*10>"
NAMEN = {"ucb1": "UCB1 (ohne Kontext)", "thompson": "Thompson (ohne Kontext)"}


def name(methode: str) -> str:
    if methode in NAMEN:
        return NAMEN[methode]
    if methode.startswith("zucb"):
        return f"UCB1 je Gruppe (G = {methode[4:]})"
    if methode.startswith("z"):
        return f"Zerlegung: Thompson je Gruppe (G = {methode[1:]})"
    if methode.startswith("linucb"):
        return f"LinUCB (α = {int(methode[6:]) / 10:g})".replace(".", ",")
    return f"Lineares Thompson (v = {int(methode[5:]) / 10:g})".replace(".", ",")


def linucb_schluessel(alpha: float) -> str:
    return f"linucb{int(round(alpha * 10)):02d}"


def gruppen_zahl(methode: str) -> int:
    if methode.startswith("zucb"):
        return int(methode[4:])
    if methode.startswith("z"):
        return int(methode[1:])
    return 1


def baue_verfahren(methode: str, seed: int, laeufe: int, d: int) -> B.Verfahren:
    if methode == "ucb1":
        return B.UCB1(seed, laeufe)
    if methode == "thompson":
        return B.Thompson(seed, laeufe)
    if methode.startswith("zucb"):
        return B.UCB1Gruppen(seed, laeufe, int(methode[4:]))
    if methode.startswith("z"):
        return B.Thompson(seed, laeufe, int(methode[1:]))
    if methode.startswith("linucb"):
        return L.LinUCB(seed, laeufe, d + 1, int(methode[6:]) / 10)
    if methode.startswith("lints"):
        return L.LinTS(seed, laeufe, d + 1, int(methode[5:]) / 10)
    raise ValueError(methode)


class _Kontext:
    """Was ein Verfahren in Runde i eines Blocks sehen darf: Merkmale und Gruppe (nicht die Wahrscheinlichkeiten)."""

    __slots__ = ("x", "phi", "cent", "phi_merkmale")

    def __init__(self, cent):
        self.cent = cent

    def setze(self, x, phi):
        self.x, self.phi = x, phi
        self.phi_merkmale = X.features(x)

    def gruppe(self, G: int):
        return X.gruppen(self.x, self.phi, G, self.cent)


@dataclass(frozen=True)
class Lauf:
    methode: str
    marken: np.ndarray          # Runden, zu denen der Regret gemerkt wurde
    regret: np.ndarray          # (len(marken), Läufe), kumuliert
    wahlen: np.ndarray | None   # (T, Läufe) gewählte Station, nur auf Wunsch


def simuliere(inst: X.Instanzen, methode: str, T: int, seed: int | None = None, schritt: int = C.SCHRITT, mit_wahlen: bool = False, block: int = C.BLOCK) -> Lauf:
    """T Runden eines Verfahrens auf allen Läufen der Instanzen. Zufall aus `seed` (Vorgabe: Seed der Instanzen)."""
    seed = inst.seed if seed is None else int(seed)
    welt, S = inst.welt, inst.laeufe
    G = gruppen_zahl(methode)
    verfahren = baue_verfahren(methode, seed, S, welt.d)
    cent = X.zentren(welt, seed, S, G) if G > 1 else None
    ctx = _Kontext(cent)
    zeilen = np.arange(S)
    kumuliert = np.zeros(S)
    marken, kurve = [], []
    wahlen = np.empty((T, S), dtype=np.int8) if mit_wahlen else None
    for start in range(0, T, block):
        runden = np.arange(start, min(start + block, T))
        xs, phis = X.kontexte(welt, seed, S, runden)
        u = X.ergebnis_zahlen(seed, S, runden)
        verfahren.bereite_vor(runden)
        for i, t in enumerate(range(runden[0], runden[-1] + 1)):
            x = xs[i]
            ctx.setze(x, None if phis is None else phis[i])
            a = verfahren.waehle(i, t, ctx)
            p = inst.probs(x)
            pa = p[zeilen, a]
            verfahren.lerne(a, (u[i] < pa).astype(np.float64))
            kumuliert += p.max(axis=1) - pa
            if mit_wahlen:
                wahlen[t] = a
            if (t + 1) % schritt == 0 or t + 1 == T:
                marken.append(t + 1)
                kurve.append(kumuliert.copy())
    return Lauf(methode, np.array(marken), np.array(kurve), wahlen)
