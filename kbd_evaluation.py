"""Kennzahlen, Verdikte und die vorgerechnete Tabelle. Jedes Verdikt ist eine reine Funktion (Art, Text)."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import kbd_algorithms as A
import kbd_constants as C
import kbd_context as X

TABELLE_PFAD = Path(__file__).resolve().parent / "kbd_tabelle.json"
RATE_NULL = 1e-9     # darunter gilt die Rate der festen Station als null: der Kontext ändert die beste Station nie


@dataclass(frozen=True)
class Settings:
    welt: int = C.WELT_DEFAULT
    G: int = C.G_DEFAULT
    alpha: float = C.ALPHA_DEFAULT
    T: int = C.T_DEFAULT
    laeufe: int = C.LAEUFE_DEFAULT
    seed: int = C.SEED_DEFAULT


def welt(i: int) -> X.Welt:
    return X.Welt(*C.WELTEN[i])


# --- Anzeige ----------------------------------------------------------------------------------------------------------------------------------

def zahl(x: float, stellen: int = 1) -> str:
    """Deutsches Dezimalkomma; ab 1000 ohne Nachkommastelle mit Tausenderpunkt."""
    if abs(x) >= 1000:
        return f"{round(x):,}".replace(",", ".")
    s = f"{x:.{stellen}f}".replace(".", ",")
    return s[1:] if s.startswith("-") and float(s.replace(",", ".")) == 0 else s


def prozent(x: float, stellen: int = 0) -> str:
    return zahl(100.0 * x, stellen) + " %"


def laeufe_text(n: int) -> str:
    return f"{n} {'Lauf' if n == 1 else 'Läufen'}"


# --- Kennzahlen -------------------------------------------------------------------------------------------------------------------------------

def mittel_se(x) -> tuple:
    """Mittelwert und Standardfehler des Mittels (Stichprobenstreuung / Wurzel n); bei einem Wert ist der Standardfehler 0."""
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def siege(r_a, r_b) -> int:
    """In wie vielen Läufen (gepaart) hat a weniger Regret als b?"""
    return int(np.sum(np.asarray(r_a) < np.asarray(r_b)))


def anteil_zerlegung(r_ignorant, r_zerlegung, r_linucb) -> dict:
    """Welchen Teil des Vorsprungs von LinUCB gegenüber dem Ignorieren holt die Zerlegung ein? (R_ign - R_z) / (R_ign - R_lin), je über die Mittel der gepaarten Läufe.

    Der Anteil ist nur sinnvoll, wenn LinUCB messbar vorn liegt (Vorsprung >= VORSPRUNG_SE gepaarte Standardfehler); sonst "ok" = False.
    Standardfehler des Verhältnisses nach der Delta-Methode (ohne Zufall)."""
    r_i, r_z, r_l = (np.asarray(v, dtype=float) for v in (r_ignorant, r_zerlegung, r_linucb))
    vorsprung = r_i - r_l
    m_v, se_v = mittel_se(vorsprung)
    ok = bool(m_v > 0 and m_v >= C.VORSPRUNG_SE * se_v)
    gewinn = r_i - r_z
    anteil = se = float("nan")
    if ok:
        anteil = float(gewinn.mean() / m_v)
        _, se_rest = mittel_se(gewinn - anteil * vorsprung)
        se = float(se_rest / m_v)
    return {"ok": ok, "vorsprung": m_v, "vorsprung_se": se_v, "anteil": anteil, "se": se}


def spaete_steigung(marken, regret_mittel, T: int) -> float:
    """Regret je Runde in der zweiten Hälfte: (R(T) - R(m)) / (T - m) mit m = letzte gemerkte Runde <= T/2."""
    marken = np.asarray(marken)
    m = marken[marken <= T / 2]
    if len(m) == 0:
        return float(regret_mittel[-1] / T)
    i = len(m) - 1
    return float((regret_mittel[-1] - regret_mittel[i]) / (T - marken[i]))


# --- Verdikte (reine Funktionen: (Art, Text)) -----------------------------------------------------------------------------------------------

def urteil_lohnt(anzahl_siege: int, laeufe: int) -> str:
    """"lohnt", "lohnt nicht" oder "gemischt" nach dem Anteil der Läufe, in denen LinUCB weniger Regret hat als Thompson ohne Kontext (ganzzahlig verglichen)."""
    if anzahl_siege * 10 >= round(C.ANTEIL_LOHNT * 10) * laeufe:
        return "lohnt"
    if anzahl_siege * 10 <= round(C.ANTEIL_LOHNT_NICHT * 10) * laeufe:
        return "lohnt nicht"
    return "gemischt"


def verdict_lohnt(anzahl_siege: int, laeufe: int, lin: float, ign: float, T: int, r_fest: float) -> tuple:
    """Ändert der Kontext in den gerechneten Instanzen die beste Station nie (r_fest = 0), steht das vor jeder Siegzahl: Dann kann Kontextwissen nichts gewinnen."""
    kopf = (f"LinUCB hat nach {zahl(T, 0)} Runden in {anzahl_siege} von {laeufe} Läufen weniger Regret als Thompson ohne Kontext; im Mittel {zahl(lin)} gegen {zahl(ign)}. ")
    if r_fest < RATE_NULL:
        zusatz = "Ein Vorsprung von LinUCB kommt hier nicht daher, dass je nach Kontext eine andere Station besser wäre." if anzahl_siege > 0 else "Zu gewinnen gibt es durch den Kontext nichts."
        return "warning", "**Der Kontext kann sich hier nicht lohnen: Er ändert die beste Station nie.** " + kopf + zusatz
    urteil = urteil_lohnt(anzahl_siege, laeufe)
    if urteil == "lohnt":
        verlust = f"{zahl(r_fest * T, 0)} Erfolge" if r_fest * T >= 1.0 else "weniger als einen Erfolg"
        return "success", "**Der Kontext lohnt sich in dieser Welt.** " + kopf + f"Wer ihn ignoriert, verschenkt selbst mit der besten festen Station im Erwartungswert {verlust} in {zahl(T, 0)} Runden."
    if urteil == "lohnt nicht":
        grund = "Das Modell über den Kontext bringt hier weniger, als sein Lernen kostet." if lin >= ign else "Im Mittel liegt LinUCB zwar vorn, aber nicht in den meisten Läufen."
        return "warning", "**Der Kontext lohnt sich hier nicht.** " + kopf + grund
    return "info", "**Gemischt:** " + kopf + "Ob sich der Kontext lohnt, hängt hier von der Instanz ab (Schwellen der Demo: mindestens 90 % der Läufe = lohnt, höchstens 50 % = lohnt nicht)."


def verdict_zerlegung(info: dict, G: int, lin: float, ign: float, z: float, r_fest: float) -> tuple:
    """Die Schwellen 0, 50 % und 100 % gelten nur, wenn der Anteil mindestens NAHE_SE Standardfehler davon entfernt liegt; sonst sagt der Text, dass es nicht klar ist."""
    regret = f" Regret im Mittel: Thompson ohne Kontext {zahl(ign)}, Zerlegung {zahl(z)}, LinUCB {zahl(lin)}."
    if r_fest < RATE_NULL:
        return "info", "Der Kontext ändert die beste Station nie; es gibt durch ihn keinen Vorsprung einzuholen." + regret
    if not info["ok"]:
        if info["vorsprung"] <= 0:
            return "info", (f"LinUCB hat hier keinen Vorsprung vor Thompson ohne Kontext (im Mittel {zahl(lin)} gegen {zahl(ign)}); die Zerlegung mit G = {G} liegt bei {zahl(z)}. "
                            "Einen Anteil am Vorsprung gibt es dann nicht.")
        return "info", (f"LinUCB liegt nur um {zahl(info['vorsprung'])} ± {zahl(info['vorsprung_se'])} vorn, weniger als {C.VORSPRUNG_SE:.0f} Standardfehler; "
                        "ein Anteil am Vorsprung wäre nicht aussagekräftig.")
    a, se = info["anteil"], info["se"]
    spanne = C.NAHE_SE * se
    wert = f"**{prozent(a)} ± {prozent(se)}**"
    if a < -spanne:
        kind, satz = "warning", f"Die Zerlegung mit G = {G} ist hier schlechter als Ignorieren ({wert} des Vorsprungs)."
    elif a <= spanne:
        kind, satz = "warning", f"Die Zerlegung mit G = {G} holt vom Vorsprung von LinUCB nichts Messbares ein ({wert}); mit Gruppen ist man hier nicht messbar besser als ohne Kontext."
    elif a - spanne > 1.0:
        kind, satz = "success", f"Die Zerlegung mit G = {G} liegt sogar vor LinUCB ({wert} des Vorsprungs)."
    elif a - spanne > 0.5:
        kind, satz = "success", f"Eine Zerlegung in {G} Gruppen holt mehr als die Hälfte des Vorsprungs von LinUCB ein: {wert}."
    elif a + spanne < 0.5:
        kind, satz = "info", f"Eine Zerlegung in {G} Gruppen holt weniger als die Hälfte des Vorsprungs von LinUCB ein: {wert}."
    else:
        kind, satz = "info", f"Eine Zerlegung in {G} Gruppen holt {wert} des Vorsprungs von LinUCB ein; ob das mehr oder weniger als die Hälfte ist, ist hier nicht klar."
    return kind, satz + regret


# --- Die vorgerechnete Tabelle ----------------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def tabelle() -> dict:
    return json.loads(TABELLE_PFAD.read_text(encoding="utf-8"))


def zelle(welt_i: int, seed: int = C.SEED_DEFAULT) -> dict:
    return tabelle()["welten"][welt(welt_i).name][str(seed)]


def zellen_regret(welt_i: int, methode: str, T: int = C.TABELLE_T, seed: int = C.SEED_DEFAULT) -> np.ndarray:
    """Regret je Lauf (50 Werte) zum Zeitpunkt T (eine der gemerkten Marken)."""
    return np.asarray(zelle(welt_i, seed)["regret"][methode][list(C.TABELLE_MARKEN).index(T)], dtype=float)


def rate_mittel(welt_i: int, schluessel, seed: int = C.SEED_DEFAULT) -> float:
    return float(np.mean(zelle(welt_i, seed)["raten"][str(schluessel)]))


def zellen_auswertung(welt_i: int, T: int = C.TABELLE_T, seed: int = C.SEED_DEFAULT, alpha: float = 1.0) -> dict:
    """Eine Zeile der Tabelle: Mittelwerte und Standardfehler je Verfahren, Siege von LinUCB, Anteile der Zerlegung, Raten."""
    R = {m: zellen_regret(welt_i, m, T, seed) for m in C.TABELLE_METHODEN}
    lin = R[A.linucb_schluessel(alpha)]
    out = {"mittel": {m: mittel_se(v) for m, v in R.items()}, "siege": siege(lin, R["thompson"]), "laeufe": len(lin)}
    out["anteile"] = {G: anteil_zerlegung(R["thompson"], R[f"z{G}"], lin) for G in C.G_WERTE}
    out["raten"] = {"fest": rate_mittel(welt_i, "fest", seed), **{G: rate_mittel(welt_i, G, seed) for G in C.G_WERTE}}
    out["urteil"] = urteil_lohnt(out["siege"], out["laeufe"])
    return out


def mehrkosten_ohne_kontext(d: int, T: int = C.TABELLE_T, seed: int = C.SEED_DEFAULT) -> float:
    """Regret von LinUCB (alpha = 1) minus Thompson in der Welt s = 0, delta = 0,1 mit diesem d: was das Lernen der Parameter kostet, wenn es nichts zu lernen gibt."""
    i = C.WELTEN.index((d, "uni", 0.0, 0.1))
    return float(zellen_regret(i, "linucb10", T, seed).mean() - zellen_regret(i, "thompson", T, seed).mean())
