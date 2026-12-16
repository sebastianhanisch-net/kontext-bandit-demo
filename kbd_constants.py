"""Konstanten: gemessene Welten, Regler, feste Annahmen, Farben und Presets."""

K = 5                                     # Ladestationen
LAMBDA = 1.0                              # Ridge-Parameter
CHOL_AUFSCHLAG = 1e-10                    # Diagonalaufschlag vor der Cholesky-Zerlegung (LinTS)
GLEICH_TOL = 1e-12                        # Werte so nah am Maximum gelten als gleich (Zufall entscheidet)
GIPFEL_ANTEIL = 0.4                       # Stoßzeiten: je 40 % um 8 und 17 Uhr, 20 % gleichverteilt
GIPFEL_SIGMA = 0.35                       # Streuung der Spitzen als Winkel (rad), rund 1,3 Stunden
RATEN_RASTER = 7200                       # d = 2: Winkelraster für die Raten (teilbar durch 2, 3, 5, 8, 12: kein Raster-Punkt liegt auf einer Sektorgrenze)
RATEN_PUNKTE = 20000                      # d = 5: Stichprobe je Lauf für die Raten
SCHRITT = 100                             # Abstand der gemerkten Regret-Werte
BLOCK = 500                               # Runden je Block der vorab gezogenen Zufallszahlen

# Die fünfzehn gemessenen Welten: (d, Verteilung, s, delta). Nur über diese Welten werden Zahlen behauptet.
WELTEN = (
    (2, "uni", 0.0, 0.1), (2, "uni", 0.05, 0.1), (2, "uni", 0.1, 0.1), (2, "uni", 0.2, 0.1), (2, "uni", 0.4, 0.1),
    (2, "uni", 0.1, 0.0), (2, "uni", 0.2, 0.0),
    (2, "spitzen", 0.1, 0.1), (2, "spitzen", 0.2, 0.1), (2, "spitzen", 0.2, 0.0),
    (5, "uni", 0.0, 0.1), (5, "uni", 0.1, 0.1), (5, "uni", 0.2, 0.1), (5, "uni", 0.4, 0.1), (5, "uni", 0.2, 0.0),
)
WELT_DEFAULT = 3                          # Tageszeit, gleichmäßig, s = 0,2, delta = 0,1


def welt_name(i: int) -> str:
    d, dist, s, delta = WELTEN[i]
    kontext = "Tageszeit" if d == 2 else "Fünf Merkmale"
    wann = " mit Stoßzeiten" if dist == "spitzen" else ""
    return f"{kontext}{wann}: Stärke s = {s:g}, Vorsprung δ = {delta:g}".replace(".", ",")


WELT_NAMEN = tuple(welt_name(i) for i in range(len(WELTEN)))

G_WERTE = (2, 3, 5, 8, 12)
G_DEFAULT = 5
ALPHA_WERTE = (0.5, 1.0)
ALPHA_DEFAULT = 1.0
T_WERTE = (500, 1000, 2000, 3000, 5000, 10000)
T_DEFAULT = 10000
LAEUFE_MIN, LAEUFE_MAX, LAEUFE_DEFAULT, LAEUFE_SCHRITT = 5, 30, 20, 5
SEED_MAX = 999999
SEED_DEFAULT = 1                          # auch der Zufalls-Seed der Tabelle: Läufe 1 bis 30 der App sind die ersten 30 der Tabelle
SEED_GEGENPROBE = 2                       # zweiter Zufalls-Seed der Tabelle (Gegenprobe)
TABELLE_LAEUFE = 50
TABELLE_T = 10000
TABELLE_MARKEN = (500, 1000, 2000, 3000, 5000, 10000)
TABELLE_METHODEN = ("ucb1", "thompson", "z2", "z3", "z5", "z8", "z12", "zucb5", "linucb05", "linucb10", "lints05")
LINTS_V = 0.5

# Schwellen der Verdikte
ANTEIL_LOHNT = 0.9                        # LinUCB „lohnt“, wenn es in mindestens diesem Anteil der Läufe weniger Regret hat als Thompson ohne Kontext
ANTEIL_LOHNT_NICHT = 0.5                  # bei höchstens diesem Anteil „lohnt nicht“, dazwischen „gemischt“
VORSPRUNG_SE = 3.0                        # Anteil der Zerlegung nur, wenn LinUCB mindestens so viele gepaarte Standardfehler vorn liegt
NAHE_SE = 2.0                             # Abstand von der Null, ab dem ein Anteil „messbar“ heißt

FARBEN = {"thompson": "#4c78a8", "ucb1": "#9e9e9e", "zerlegung": "#E67E22", "linucb": "#2F6B65", "lints": "#8e44ad"}
STATION_NAMEN = ("A", "B", "C", "D", "E")
STATION_FARBEN = ("#2F6B65", "#E67E22", "#4c78a8", "#8e44ad", "#C0392B")

# Presets: Standardfall zuerst; fehlende Schlüssel meinen den Standardwert. Alle fünf sind Welten, in denen das Urteil klar ist (weit weg von den Schwellen).
PRESETS = {
    "Standardfall: Tageszeit ändert die Rangfolge": {"welt": WELT_DEFAULT},
    "Gegenfall: Kontext ändert nichts": {"welt": 0},
    "Starker Kontext": {"welt": 4},
    "Stoßzeiten": {"welt": 9},
    "Fünf Merkmale: Zerlegung holt wenig": {"welt": 13},
}
PRESET_HELP = {
    "Standardfall: Tageszeit ändert die Rangfolge": "Tageszeit, s = 0,2, δ = 0,1: LinUCB hat in allen 20 Läufen weniger Regret als Thompson ohne Kontext (124,5 gegen 900,5); fünf Gruppen holen 83 % dieses Vorsprungs ein.",
    "Gegenfall: Kontext ändert nichts": "s = 0: LinUCB hat nichts zu gewinnen und kostet mehr (129,6 gegen 75,1); es ist nur in 5 von 20 Läufen besser.",
    "Starker Kontext": "s = 0,4: ohne Kontext 2303 Regret, LinUCB 49,0; fünf Gruppen holen 91 % des Vorsprungs ein.",
    "Stoßzeiten": "Die Runden häufen sich um 8 und 17 Uhr, δ = 0: LinUCB ist in allen 20 Läufen besser als Thompson ohne Kontext (85,2 gegen 1151).",
    "Fünf Merkmale: Zerlegung holt wenig": "Fünf Merkmale, s = 0,4: Fünf Gruppen holen hier nur 29 % des Vorsprungs von LinUCB ein.",
}
