# Kontextuelle Bandits: Lohnt sich die Tageszeit? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-kontext-bandit-demo.streamlit.app/)**

Drittes Stück der Reihe „Bandits: Entscheiden, während man lernt“ in der „Konzepte“-Linie der Website „Sebastian Hanisch – Operations Research und Machine Learning“. Ein Roboter wählt in jeder Runde eine von **fünf Ladestationen**;
welche die beste ist, hängt von einem **Kontext** ab, etwa von der Tageszeit. Die Demo vergleicht **LinUCB** (lineares Modell je Station) mit **Thompson Sampling ohne Kontext** und mit einer **groben Zerlegung** (je Tageszeit-Abschnitt ein eigener Thompson-Bandit).
Ausgangspunkt ist die Demo [Bandit – Exploration gegen Exploitation](https://sebastianhanisch-bandit-demo.streamlit.app/) ([Repo](https://github.com/sebastian-hanisch/bandit-demo)), Vorgänger der Linie sind
[Bandit-Optimum](https://sebastianhanisch-bandit-optimum-demo.streamlit.app/) und [Untere Schranke](https://sebastianhanisch-bandit-untere-schranke-demo.streamlit.app/), Nachfolger ist
[Modellfehler](https://sebastianhanisch-kontext-modellfehler-demo.streamlit.app/) ([Repo](https://github.com/sebastianhanisch-net/kontext-modellfehler-demo)).

## Warum dieses Problem

„Mehr Kontext ist besser“ klingt selbstverständlich. Kontext kostet aber Parameter: Ändert er nichts an der Rangfolge der Stationen, lernt man sie umsonst. Die Kernbotschaft, nur für die fünfzehn gemessenen Welten:
**Im Mittel liegt LinUCB dort vorn, wo der Kontext die beste Station wechselt und was man dadurch verliert, größer ist als die Lernkosten („lohnt“, also vorn in 90 % der Läufe, ist strenger und in der Stoßzeiten-Welt mit s = 0,1 nicht sicher erfüllt); eine grobe Zerlegung in fünf Gruppen holt bei der Tageszeit oft den größten Teil davon ein, bei fünf Merkmalen höchstens etwa die Hälfte, und in fünf der fünfzehn Welten ist sie schlechter als gar kein Kontext (in vier davon lohnt sich auch LinUCB nicht).**

## Modell

* **Welt** (`kbd_context.py`): je Runde ein Kontext *x* mit ‖*x*‖ = 1, fünf Stationen mit *p_k(x)* = *μ_k* + *s* · ⟨*w_k*, *x*⟩, ‖*w_k*‖ = 1, *μ_A* = 0,5 + *δ*, sonst 0,5; je Lauf eigene Gewichte *w_k*. **Tageszeit** (*d* = 2): *x* ist der Punkt auf dem Kreis, gleichverteilt oder mit **Stoßzeiten** (je 40 % um 8 und 17 Uhr,
  Streuung 0,35 im Winkelmaß, das sind rund 1,3 Stunden, 20 % gleichverteilt). **Fünf Merkmale** (*d* = 5): gleichverteilt auf der Kugel. Der Kontext hängt nie von den Wahlen ab.
* **Regret:** je Runde max_k *p_k(x_t)* − *p_{a_t}(x_t)*, also gegen die beste Station **je Kontext** (Pseudo-Regret).
* **Verfahren:** **LinUCB**, je Station Ridge-Regression (λ = 1, Merkmal (*x*, 1)), Index θ̂ᵀφ + α √(φᵀA⁻¹φ), α = 1 oder 0,5 (Algorithmus 1 „disjunkt“ aus Li et al. 2010; α ist hier gewählt, nicht der Wert der Arbeit), Sherman-Morrison-Fortschreibung;
  **lineares Thompson** (v = 0,5, nur in der Tabelle); **Thompson** und **UCB1 ohne Kontext** (Kopie der Rechenregeln aus der Demo „Bandits“); **Zerlegung**: Thompson je Gruppe, bei der Tageszeit *G* gleich breite Sektoren ab 0 Uhr, bei fünf Merkmalen die Zellen um *G* zufällige Punkte (*G* = 2, 3, 5, 8, 12).
* **Gleichstände:** Indizes, die höchstens 10⁻¹² unter dem Maximum liegen, gelten als gleich; der Zufall (eigener Strom) wählt. Nie „kleinster Index“, weil Station A den Vorsprung trägt.
* **Zufall** (`kbd_rng.py`): SplitMix64, zählerbasiert: jeder Wert hängt nur von Seed, Strom, Lauf, Station und Nummer ab. Alle Verfahren sehen dieselben Kontexte und dieselbe Ergebniszahl je Runde (gekoppelte Läufe); der *r*-te Lauf ist bei jeder Zahl von Läufen derselbe.

## Methodik

* **Verdikt „lohnt“:** LinUCB (α = 1 oder wie gewählt) hat in mindestens 90 % der Läufe weniger Regret als Thompson ohne Kontext; „lohnt nicht“ bei höchstens 50 %, dazwischen „gemischt“ (Schwellen dieser Demo, keine aus der Literatur). Ändert der Kontext in den gerechneten Instanzen die beste Station nie (*r*_fest = 0), steht das vor jeder Siegzahl: Der Kontext kann sich dann nicht lohnen, auch wenn LinUCB in kurzen oder wenigen Läufen vorn liegt.
* **Anteil der Zerlegung:** (Regret ohne Kontext − Regret der Zerlegung) / (Regret ohne Kontext − Regret von LinUCB), über die Mittel der Läufe, Standardfehler nach der Delta-Methode. Nur gezeigt, wenn LinUCB mindestens 3 gepaarte Standardfehler vorn liegt. „Mehr“ oder „weniger als die Hälfte“ und „vor LinUCB“ sagt die App nur, wenn der Anteil mehr als zwei Standardfehler von 50 % bzw. 100 % entfernt ist.
* **Raten** (`kbd_decompose.py`): *r*_fest = E[max_k *p_k*] − max_k E[*p_k*] (was die beste feste Station je Runde verschenkt) und *r_G* das Gleiche je Gruppe; bei der Tageszeit als Summe über 7200 Winkel, bei fünf Merkmalen aus 20 000 gezogenen Kontexten.
* **Tabelle** (`kbd_tabelle.json`, Erzeuger `tools/kbd_tabellen.py`): alle fünfzehn Welten, 50 Läufe, *T* = 10 000, Zufalls-Seeds 1 und 2; die App rechnet live bis 30 Läufe und zeigt die Tabelle zum Vergleich. Die Regler der App lassen nur die gemessenen Welten zu.

## Befunde (gemessen, keine Behauptungen)

Messbasis, wenn nichts anderes steht: **T = 10 000, 50 Läufe je Welt, jeder Lauf mit eigener Instanz, α = 1**, Mittel des Regrets über die Läufe, Zufalls-Seed 1 (Gegenprobe mit Seed 2 genannt, wo sie abweicht). Alle Zahlen stammen aus `tests/test_claims.py` bzw. `tests/test_algorithm.py`; `tests/test_tabelle.py` rechnet Stichproben der Tabelle neu.

| Welt (*r*_fest·T) | Thompson ohne Kontext | Zerlegung G = 5 | LinUCB | lineares Thompson | LinUCB besser in |
|---|---|---|---|---|---|
| Tageszeit, s = 0, δ = 0,1 (0) | 68,5 | 251,0 | 115,1 | 170,8 | 8 von 50 |
| Tageszeit, s = 0,05, δ = 0,1 (0) | 74,3 | 231,8 | 121,2 | 158,6 | 7 von 50 |
| Tageszeit, s = 0,1, δ = 0,1 (203) | 278,5 | 236,1 | 122,2 | 145,6 | 46 von 50 |
| Tageszeit, s = 0,2, δ = 0,1 (877) | 956,5 | 262,8 | 109,5 | 126,8 | 50 von 50 |
| Tageszeit, s = 0,4, δ = 0,1 (2355) | 2429 | 293,2 | 59,1 | 92,7 | 50 von 50 |
| Tageszeit, s = 0,1, δ = 0 (771) | 771,5 | 250,6 | 116,0 | 152,7 | 50 von 50 |
| Tageszeit, s = 0,2, δ = 0 (1543) | 1543 | 274,1 | 100,4 | 128,0 | 50 von 50 |
| Stoßzeiten, s = 0,1, δ = 0,1 (201) | 274,0 | 194,1 | 123,8 | 137,7 | 42 von 50 |
| Stoßzeiten, s = 0,2, δ = 0,1 (846) | 920,1 | 213,4 | 89,2 | 126,8 | 49 von 50 |
| Stoßzeiten, s = 0,2, δ = 0 (1135) | 1226 | 232,9 | 80,4 | 126,2 | 50 von 50 |
| Fünf Merkmale, s = 0, δ = 0,1 (0) | 68,5 | 242,2 | 244,7 | 254,3 | 0 von 50 |
| Fünf Merkmale, s = 0,1, δ = 0,1 (36) | 106,9 | 278,2 | 198,8 | 217,3 | 1 von 50 |
| Fünf Merkmale, s = 0,2, δ = 0,1 (373) | 442,9 | 503,5 | 165,4 | 212,6 | 50 von 50 |
| Fünf Merkmale, s = 0,4, δ = 0,1 (1301) | 1369 | 960,1 | 108,0 | 171,2 | 50 von 50 |
| Fünf Merkmale, s = 0,2, δ = 0 (1006) | 1012 | 623,2 | 161,4 | 219,7 | 50 von 50 |

| Frage | Befund | Test |
|---|---|---|
| Lohnt sich der Kontext? | Nach der Verdikt-Regel „lohnt“ in 10 Welten, „gemischt“ in einer (Stoßzeiten, s = 0,1: 42 von 50 Läufen), „lohnt nicht“ in vier (Tageszeit s = 0 und 0,05, fünf Merkmale s = 0 und 0,1). Mit Zufalls-Seed 2 wird aus der gemischten Welt „lohnt“ (47 von 50): Ihr Urteil hängt am Zufall. | `test_welten_und_urteile_der_tabelle` |
| **Gegenfall:** Was kostet Kontext, der nichts ändert (s = 0)? | LinUCB kostet gegenüber Thompson ohne Kontext das **1,68-Fache** (zwei Merkmale) bzw. **3,57-Fache** (fünf); mit Seed 2 1,42- bzw. 3,08-fach. Mit α = 0,5 1,95 bzw. 2,55 (Seed 2: 2,16 bzw. 2,08). Die Zerlegung G = 5 kostet bei zwei Merkmalen noch mehr, das 3,66-Fache (Seed 2: 3,25); bei fünf liegt sie nahe an LinUCB, mit Seed 1 darunter (3,53 gegen 3,57), mit Seed 2 darüber (3,29 gegen 3,08). In der Zerlegung lernt jede Gruppe für sich. LinUCB ist in 8 bzw. 0 von 50 Läufen besser (Seed 2: 12 bzw. 2). | `test_gegenfall_faktoren_beider_seeds` |
| Wann lohnt es sich? (nachträglich beschrieben, keine Herleitung) | In den neun gleichverteilten Welten mit δ = 0,1 liegt LinUCB genau dann vor Thompson ohne Kontext (5 Welten), wenn *r*_fest·T größer ist als die Mehrkosten von LinUCB bei s = 0: 47 (Tageszeit) bzw. 176 (fünf Merkmale); mit Seed 2 33 bzw. 166, ebenfalls in allen neun. Die beiden Welten mit s = 0 liefern die Schwelle selbst und zählen nicht als Prüfung; echte Prüfungen sind sieben. | `test_faustregel_in_den_neun_gleichverteilten_welten_mit_vorsprung` |
| Wie viel holt die Zerlegung in fünf Gruppen? | In den 11 Welten, in denen LinUCB messbar vorn liegt: bei der Tageszeit (8 Welten) **27 bis 90 %** des Vorsprungs (Seed 2: 35 bis 90 %). Bei fünf Merkmalen 32 % (s = 0,4) und 46 % (s = 0,2, δ = 0); bei s = 0,2, δ = 0,1 ist sie **schlechter als ohne Kontext** (−22 ± 5 %, Seed 2: −18 ± 4 %). | `test_zerlegung_in_den_welten_mit_vorsprung` |
| Sind mehr Gruppen besser? | Nicht immer. Tageszeit, s = 0,1: G = 5 holt 27 ± 7 %, G = 12 −30 ± 12 %. Tageszeit, s = 0,4: G = 5 90 %, G = 8 und 12 je 93 %. Bei fünf Merkmalen holt G = 12 höchstens etwa die Hälfte (44 und 49 % in den Welten mit s = 0,4 und s = 0,2/δ = 0, −31 % bei s = 0,2/δ = 0,1). | `test_zerlegung_in_den_welten_mit_vorsprung` |
| Was bleibt auf lange Sicht übrig (Rate je Runde)? | Tageszeit, s = 0,2, δ = 0,1: feste Station 0,0877, fünf Gruppen 0,0085, zwölf 0,0017. Fünf Merkmale, s = 0,2, δ = 0,1: 0,0373, 0,0296, 0,0203 (bleibt steil). | `test_raten_der_readme` |
| Ab wann liegt LinUCB vorn? | In allen 11 Welten, in denen LinUCB bei T = 10 000 im Mittel vor Thompson liegt, liegt es schon bei T = 500 vorn (beide Seeds). Kürzere Läufe sind nicht gemessen. | `test_vorn_schon_bei_500_runden` |
| α = 0,5 oder α = 1? | α = 0,5 streut in allen 15 Welten stärker (Standardfehler) und liegt in 13 von 15 im Mittel höher (Seed 2: 12). | `test_alpha_halb_streut_mehr_und_liegt_meist_hoeher` |
| Ist Thompson der richtige Vergleich? | Der Regret von UCB1 ohne Kontext ist in keiner Welt kleiner als das 0,999-Fache des Regrets von Thompson (beide Seeds). UCB1 je Gruppe ist bei G = 5 in allen 15 Welten schlechter als Thompson je Gruppe (andere G sind nicht gerechnet), deshalb zeigt die App nur Thompson. | `test_ignorierer_und_gruppen_mit_ucb1` |
| Lineares Thompson statt LinUCB? | LinUCB liegt in 15 von 15 Welten nicht über linearem Thompson mit v = 0,5 (Seed 2: 14). Nur diese eine Einstellung von v ist gemessen. | `test_lineares_thompson_gegen_linucb` |
| Voreinstellungen der App (erste 20 Läufe) | Standardfall: 124,5 (LinUCB) gegen 900,5 ohne Kontext, 20 von 20 Läufen, fünf Gruppen holen 83 %. Gegenfall: 129,6 gegen 75,1, 5 von 20. Starker Kontext: 2303 ohne Kontext, 49,0 mit LinUCB, 91 %. Stoßzeiten (δ = 0): 20 von 20, 85,2 gegen 1151 ohne Kontext, 87 %. Fünf Merkmale s = 0,4: 29 %. | `test_zahlen_der_voreinstellungen_sind_die_ersten_20_laeufe`, `test_app_laeufe_sind_die_ersten_laeufe_der_tabelle` |

## Von Hand

Zwei Stationen, Kontext *x* = +1 (vormittags) oder −1 (nachmittags), je ½; *p_A* = 4/5 | 2/5, *p_B* = 1/2 | 3/5. Wer den Kontext kennt, erreicht 7/10; die beste feste Station A nur 3/5 (B: 11/20). **Ignorieren kostet also 1/10 je Runde, bei T = 1000 100 Erfolge**; eine Zerlegung in die zwei Kontexte verliert auf lange Sicht nichts.
Ein Ridge-Schritt (A einmal vormittags mit Erfolg): *A* = [[2, 1], [1, 2]], θ̂ = (⅓, ⅓); der LinUCB-Index mit α = 1 ist vormittags 2/3 + √(2/3) = 1,4832, nachmittags √2 = 1,4142, der nie gezogenen Station B beide Male √2 (`tests/test_algorithm.py`).

## Literatur

Li, Chu, Langford, Schapire (2010), „A contextual-bandit approach to personalized news article recommendation“ (arXiv 1003.0146): Algorithmus 1 wird ohne bewiesene Regret-Schranke angegeben. Tabelle 1 nennt **relative Klickraten** (Verfahren geteilt durch Zufallsauswahl), **einen Lauf je Verfahren**, ausgewertet aus **Logdaten** mit zufällig gewählten Artikeln. Dort (100 % der Daten, Einsatzbucket) liegt LinUCB (disjunkt) 12,5 % über ε-greedy,
12,6 % über UCB ohne Kontext und nur 0,8 % über UCB mit fünf Gruppen (die letzten beiden Prozentwerte sind **eigene Rechnung** aus den Zahlen der Tabelle 1,795, 1,596, 1,594 und 1,781). Das ist ein anderes Setting als hier.
Bewiesene Garantien haben abgewandelte Verfahren unter **linearer Realisierbarkeit** und weiteren Voraussetzungen: SupLinUCB (Chu, Li, Reyzin, Schapire 2011), O(√(T d ln³(KT ln T/δ))) mit Wahrscheinlichkeit 1 − δ, und OFUL (Abbasi-Yadkori, Pál, Szepesvári 2011), bis auf Logarithmen √T · d. Diese Schranken sind hier nicht getestet, und Beweise wurden nicht nachvollzogen.

## Ehrliche Grenzen

* **Modellrichtig.** Die Erfolgswahrscheinlichkeit ist linear im Kontext, LinUCB schätzt also das richtige Modell. Was bei einem Modellfehler passiert, der die Rangfolge ändert, ist das Thema des nächsten Stücks und hier nicht gemessen.
* **Eine Instanzfamilie,** fünfzehn Kombinationen, 50 Läufe, keine Signifikanztests; „± Standardfehler“ ist der Standardfehler des Mittels über die Läufe (beim Anteil der Zerlegung nach der Delta-Methode). Zwischen den zwei Zufalls-Seeds der Tabelle wechselt eines der fünfzehn Urteile. Mit den 20 Läufen der App kann ein Urteil auch anders ausfallen als über 50: Die Welt Tageszeit, s = 0,1, δ = 0,1 ist mit Seed 1 dann „gemischt“ (17 von 20) statt „lohnt“.
* **Modell und Regel zugleich.** LinUCB (optimistisch) gegen Thompson (zufällig) vergleicht nicht nur mit und ohne Kontext. Beide Male Thompson-Art, lineares Thompson (Normalverteilung, v = 0,5) gegen Thompson ohne Kontext (Beta), kostet der Gegenfall das 2,49-Fache (zwei Merkmale) bzw. 3,71-Fache (fünf), mit Seed 2 das 2,08- bzw. 3,25-Fache; es ist nur eine Einstellung v gemessen.
* **α und v sind gewählt,** nicht abgestimmt und nicht die Werte der Literatur. Nur diese Werte sind gemessen.
* **Zwei Kontext-Maße:** *d* = 2 (Tageszeit) und *d* = 5; größere *d* sind nicht gemessen. Die Gruppen der Zerlegung sind fest (Sektoren ab 0 Uhr bzw. zufällige Zellen), nicht angepasst; eine besser gelegte Zerlegung könnte mehr einholen.
* **Regret gegen die beste Station je Kontext** ist nur sinnvoll, weil die Wahlen die späteren Kontexte nicht beeinflussen.
* **Kontexte unabhängig und gleichbleibend verteilt;** wandelnde Stationen sind nicht untersucht.
* **Laufzeit:** Die erste Rechnung einer neuen Einstellung dauert bei 10 000 Runden einige Sekunden (die Zeitschleife läuft in Python); danach kommt sie aus dem Zwischenspeicher.

## Verifikation

Die Suite hat 170 Tests (`pytest --collect-only -q tests`), alle bestanden auf Windows mit Python 3.14; die Linux-CI läuft mit Python 3.12.

* **Handrechnung** (`tests/test_algorithm.py`): Raten der Mini-Instanz als Bruch, ein Ridge-Schritt, die LinUCB-Indizes, der Zufallsgenerator gegen den Skalar-Standard.
* **Orakel** (`tests/test_oracle_kontext_bandit.py`): LinUCB, lineares Thompson, Thompson je Gruppe und UCB1 gegen eine einfache Schleife je Lauf (direkte Ridge-Inverse, Beta-Quantil über `scipy.stats`), Sherman-Morrison gegen die direkte Inverse nach 200 Zügen, die Raten gegen Monte Carlo und gegen Aufzählung.
* **Eigenschaften** (`tests/test_eigenschaften.py`): Lauf *r* hängt nicht an der Zahl der Läufe oder an der Blockgröße; G = 1 ist Thompson ohne Kontext; Gruppen = Kontexte ergibt einen Bandit je Kontext; ohne Kontextwirkung kostet die beste feste Station nichts.
* **Tabelle** (`tests/test_tabelle.py`), **Zahlen** (`tests/test_claims.py`), **Verdikte** (`tests/test_verdicts.py`), **Presets** (`tests/test_presets.py`).
* **Oberfläche:** AppTest (jeder Button, jede Auswahl an den Rändern, alle fünfzehn Welten, alle Minima und Maxima zugleich, Permalink), Layout und Footer.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.streamlit/config.toml` | Streamlit-Einstellungen |
| `app.py` | Streamlit-App |
| `kbd_context.py` | Vehikel: Instanzen, Kontexte, Wahrscheinlichkeiten, Gruppen |
| `kbd_bandit.py` | UCB1, Thompson, je Gruppe (Verfahren ohne Modell) |
| `kbd_linear.py` | LinUCB, lineares Thompson, Ridge, Sherman-Morrison |
| `kbd_algorithms.py` | Simulationsschleife über alle Läufe |
| `kbd_decompose.py` | Raten der festen Station und der Zerlegung |
| `kbd_evaluation.py` | Kennzahlen, Verdikte, Tabelle |
| `kbd_rng.py`, `kbd_threads.py` | Zufall (SplitMix64), BLAS auf einen Thread |
| `kbd_constants.py`, `kbd_presets.py`, `kbd_layout.py`, `kbd_visualization.py` | Welten und Regler, Permalink und Presets, fester Kopf, Abbildungen |
| `kbd_tabelle.json`, `tools/kbd_tabellen.py` | vorgerechnete Tabelle und ihr Erzeuger |
| `tests/` | Handrechnung, Orakel, Eigenschaften, Tabelle, Zahlen, Verdikte, Presets, Layout, AppTest, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

* **Modellfehler** (nichtlineare Abhängigkeit): das nächste Stück der Linie, baut auf `kbd_context.py` (dort nur `probs` ersetzen) und `kbd_linear.py` auf.
* **Gemeinsame Parameter** über die Stationen (hybrides LinUCB) und neuronale Netze.
* **Mehr als fünf Merkmale:** in dieser Demo nicht gemessen.
* **UCB1 je Gruppe** und **lineares Thompson** in der App: nur in der Tabelle.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Tabelle neu rechnen: `python tools/kbd_tabellen.py`. Gebaut mit Streamlit, Plotly, NumPy und SciPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
