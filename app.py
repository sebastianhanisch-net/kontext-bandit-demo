"""Kontextuelle Bandits: Lohnt sich die Tageszeit? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Drittes Stück der Reihe „Bandits: Entscheiden, während man lernt“. Ein Roboter wählt eine von fünf Ladestationen; welche die beste ist, hängt vom Kontext ab (Tageszeit oder fünf Merkmale).
LinUCB lernt je Station ein lineares Modell, Thompson Sampling ignoriert den Kontext, eine Zerlegung lässt Thompson je Kontextgruppe laufen. Die Demo zeigt, wann sich der Kontext lohnt,
wie viel eine grobe Zerlegung davon einholt und was passiert, wenn der Kontext gar nichts ändert.

Lauffähig mit: streamlit run app.py
"""

import kbd_threads  # noqa: F401  (vor numpy: ein Thread für die kleinen linearen Systeme)

import numpy as np
import streamlit as st

import kbd_algorithms as A
import kbd_constants as C
import kbd_context as X
import kbd_decompose as D
import kbd_evaluation as ev
from kbd_layout import dunkles_design, kopf_css
from kbd_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from kbd_visualization import build_anteile, build_raten, build_regret, build_tageszeit, build_wahlen_balken, build_wahlen_stunden, stunden_anteile

st.set_page_config(page_title="Kontextuelle Bandits: Lohnt sich die Tageszeit? – Sebastian Hanisch", layout="wide")

FENSTER = 2000      # so viele letzte Runden zeigt die Ansicht „Ein Lauf“ (höchstens die Hälfte von T)


@st.cache_resource(show_spinner=False, max_entries=32)
def _instanzen(welt_i, laeufe, seed):
    return X.baue_instanzen(ev.welt(welt_i), laeufe, seed)


@st.cache_data(show_spinner=False, max_entries=60)
def _lauf(welt_i, methode, T, laeufe, seed):
    lauf = A.simuliere(_instanzen(welt_i, laeufe, seed), methode, T, mit_wahlen=True)
    return lauf.marken, lauf.regret, lauf.wahlen


@st.cache_data(show_spinner=False, max_entries=60)
def _raten(welt_i, laeufe, seed, G):
    r = D.raten(_instanzen(welt_i, laeufe, seed), Gs=(G,))
    return float(r["fest"].mean()), float(r[G].mean())


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in kbd_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🕒 Kontextuelle Bandits: Lohnt sich die Tageszeit?")
st.markdown(
    """
Ein Roboter wählt in jeder Runde eine von **fünf Ladestationen** und erfährt nur, ob es an dieser Station geklappt hat. Die beste Station hängt aber von einem **Kontext** ab, etwa von der **Tageszeit**.
**LinUCB** lernt je Station ein lineares Modell über den Kontext; wer ihn ignoriert (**Thompson Sampling**), verliert auch mit der besten festen Station, sobald sich die Rangfolge ändert.
Dazwischen liegt eine **grobe Zerlegung**: je Tageszeit-Abschnitt ein eigener Thompson-Bandit. Die Frage dieser Demo: **Wann lohnt sich der Kontext, und wie viel holt die Zerlegung davon schon ein?**

Weiter unten: das **Experiment** über viele Instanzen, die **Gegenprobe Zerlegung**, der **Gegenfall** (der Kontext ändert nichts), eine Tabelle über **fünfzehn gemessene Welten**, ein **🧮 Beispiel von Hand**,
**🚧 Wo die Annahmen enden** und die **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/lohnt-sich-die-tageszeit-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Ein Lagerroboter wählt immer wieder eine von mehreren **Ladestationen** und sieht nur, wie es an der gewählten ausgeht. Welche Station die beste ist, kann von der Uhrzeit abhängen. Eine Information, die man vor der Wahl sieht, heißt **Kontext**.

Wer den Kontext mitlernt, hat mehr zu schätzen, und dieses Lernen kostet Versuche. Das lohnt sich erst, wenn der Kontext die beste Station wechselt und der so vermeidbare Verlust größer ist als diese Lernkosten. Die Demo vergleicht einen Roboter ohne Uhr, einen mit eigenen Zählern je Tagesabschnitt und **LinUCB**, das für jede Station eine einfache Regel über den Kontext lernt.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/lohnt-sich-die-tageszeit-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert LinUCB (und die beiden Vergleiche)", expanded=True):
    st.markdown(
        r"""
1. **Die Welt:** Je Runde kommt ein Kontext $x$ (Tageszeit als Punkt auf dem Kreis oder fünf Merkmale). Station $k$ liefert mit der Wahrscheinlichkeit $p_k(x) = \mu_k + s\,\langle w_k, x\rangle$ einen Erfolg.
   Die **Stärke** $s$ sagt, wie stark der Kontext wirkt, der **Vorsprung** $\delta$, um wie viel Station A im Grunde besser ist ($\mu_A = 0{,}5 + \delta$).
2. **LinUCB** schätzt je Station $\hat\theta_k$ per Ridge-Regression und wählt die Station mit dem größten $\hat\theta_k^\top(x,1) + \alpha\cdot\text{Unsicherheit}$: hoffnungsvoll, wo wenig bekannt ist.
3. **Thompson ohne Kontext** führt je Station nur zwei Zähler (Erfolge, Misserfolge) und ignoriert $x$.
4. **Zerlegung:** $G$ Gruppen (bei der Tageszeit $G$ gleich breite Abschnitte ab 0 Uhr, bei fünf Merkmalen die Zellen um $G$ zufällige Punkte), in jeder ein eigener Thompson-Bandit.
5. **Gemessen** wird der **Regret**: je Runde die Lücke zur besten Station für diesen Kontext, $\max_k p_k(x_t) - p_{a_t}(x_t)$, aufsummiert.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Welt** (nur gemessene Kombinationen)")
    welt_i = st.selectbox("Welt", options=list(range(len(C.WELTEN))), format_func=lambda i: C.WELT_NAMEN[i], key="welt_select",
                          help="Tageszeit (zwei Merkmale) oder fünf Merkmale; Stärke s der Kontextabhängigkeit; Vorsprung δ der Station A; mit Stoßzeiten häufen sich die Runden um 8 und 17 Uhr. Zur Wahl stehen nur die fünfzehn gemessenen Kombinationen.")
    st.markdown("**Verfahren**")
    G = st.selectbox("Gruppen der Zerlegung G", options=list(C.G_WERTE), key="g_select", help="Bei der Tageszeit: G gleich breite Abschnitte (G = 5: je 4,8 Stunden). Bei fünf Merkmalen: die Zellen um G zufällige Punkte, je Lauf neu gezogen.")
    alpha = st.selectbox("LinUCB: Erkundungsfaktor α", options=list(C.ALPHA_WERTE), key="alpha_select", format_func=lambda a: ev.zahl(a),
                         help="Wie viel die Unsicherheit zählt. α = 1 ist hier gewählt, nicht das α der Arbeit von Li und Kollegen. α = 0,5 erkundet weniger und streut in diesen Messungen stärker.")
    st.markdown("**Lauf**")
    T = st.select_slider("Runden T", options=list(C.T_WERTE), key="t_slider", help="Länge eines Laufs. Die Tabelle unten ist bei T = 10 000 gerechnet.")
    laeufe = st.slider("Läufe (je eigene Instanz)", *bounds("laeufe_slider"), step=C.LAEUFE_SCHRITT, key="laeufe_slider",
                       help="Jeder Lauf hat eigene Gewichte w der Stationen. Die ersten Läufe sind für jede Zahl dieselben; die Tabelle unten rechnet mit 50 Läufen.")
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neue Instanzen", width="stretch", on_click=randomize_seed)

sync_query_params({"welt_select": int(welt_i), "g_select": int(G), "alpha_select": float(alpha), "t_slider": int(T), "laeufe_slider": int(laeufe), "seed_input": int(seed)})

settings = ev.Settings(int(welt_i), int(G), float(alpha), int(T), int(laeufe), int(seed))
w = ev.welt(settings.welt)
inst = _instanzen(settings.welt, settings.laeufe, settings.seed)
METHODE_Z = f"z{settings.G}"
METHODE_L = A.linucb_schluessel(settings.alpha)
METHODEN = ("thompson", METHODE_Z, METHODE_L)
NAMEN = {m: A.name(m) for m in METHODEN}
FARBEN = {"thompson": C.FARBEN["thompson"], METHODE_Z: C.FARBEN["zerlegung"], METHODE_L: C.FARBEN["linucb"]}
with st.spinner("Rechne die Läufe …"):
    laeufe_r = {m: _lauf(settings.welt, m, settings.T, settings.laeufe, settings.seed) for m in METHODEN}
    r_fest, r_g = _raten(settings.welt, settings.laeufe, settings.seed, settings.G)
marken = laeufe_r["thompson"][0]
ende = {m: laeufe_r[m][1][-1] for m in METHODEN}

# --- 1. Ein Lauf ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 1️⃣ Ein Lauf: Welche Station ist wann die beste?")
fenster = min(FENSTER, settings.T // 2)
runden = np.arange(settings.T - fenster, settings.T)
xs, phis = X.kontexte(w, settings.seed, settings.laeufe, runden)
beste_station = inst.probs_punkte(0, xs[:, 0, :]).argmax(axis=1)
if w.d == 2:
    st.plotly_chart(build_tageszeit(inst), width="stretch", key="tageszeit")
    st.caption("Die Erfolgswahrscheinlichkeit jeder Station über den Tag (Lauf 1). Die Quadrate zeigen, welche Station gerade die beste ist. "
               + (f"In diesem Lauf bleibt Station {C.STATION_NAMEN[int(beste_station[0])]} immer die beste." if len(set(beste_station.tolist())) == 1 else "In diesem Lauf wechselt die beste Station im Lauf des Tages."))
    stunden = np.linspace(0.5, 23.5, 24)
    beste_je_stunde = inst.probs_punkte(0, np.stack([np.cos(stunden / 24 * 2 * np.pi), np.sin(stunden / 24 * 2 * np.pi)], axis=1)).argmax(axis=1)
    st.markdown(f"**Was die Verfahren in den letzten {ev.zahl(fenster, 0)} Runden gewählt haben** (je Stunde, Anteil der Wahlen; Rahmen: beste Station)")
    reiter = st.tabs([NAMEN[METHODE_L], NAMEN[METHODE_Z], NAMEN["thompson"]])
    for tab, m in zip(reiter, (METHODE_L, METHODE_Z, "thompson")):
        with tab:
            st.plotly_chart(build_wahlen_stunden(stunden_anteile(phis[:, 0], laeufe_r[m][2][runden, 0]), beste_je_stunde), width="stretch", key=f"wahlen_{m}")
else:
    anteile_wahl = {"beste": np.bincount(beste_station, minlength=C.K) / fenster}
    namen_balken = {"beste": "beste Station (Anteil der Kontexte)"}
    for m in (METHODE_L, METHODE_Z, "thompson"):
        anteile_wahl[m] = np.bincount(laeufe_r[m][2][runden, 0].astype(int), minlength=C.K) / fenster
        namen_balken[m] = NAMEN[m]
    st.markdown(f"**Was die Verfahren in den letzten {ev.zahl(fenster, 0)} Runden gewählt haben** (Lauf 1, fünf Merkmale lassen sich nicht als Tageszeit zeichnen)")
    st.plotly_chart(build_wahlen_balken(anteile_wahl, namen_balken), width="stretch", key="wahlen_balken")
spalten = st.columns(3)
for spalte, m in zip(spalten, METHODEN):
    delta = None if m == "thompson" else ev.zahl(float(ende[m][0] - ende["thompson"][0]))
    spalte.metric(f"Regret Lauf 1: {NAMEN[m]}", ev.zahl(float(ende[m][0])), delta=delta, delta_color="inverse")
st.caption("Ein einzelner Lauf schwankt stark; entscheidend ist das Experiment über alle Läufe.")

st.markdown("---")

# --- 2. Experiment ----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment: Lohnt sich der Kontext?")
st.caption(
    f"{settings.laeufe} Läufe mit je eigener Instanz (eigene Gewichte w), {ev.zahl(settings.T, 0)} Runden, Zufalls-Seed {settings.seed}. Alle Verfahren sehen dieselben Kontexte und dieselben Ergebniszahlen. "
    "Linien: Mittel über die Läufe, Bänder: ± ein Standardfehler."
)
st.plotly_chart(build_regret({m: laeufe_r[m][1] for m in METHODEN}, marken, NAMEN, FARBEN), width="stretch", key="regret")
mittel = {m: ev.mittel_se(ende[m]) for m in METHODEN}
anzahl_siege = ev.siege(ende[METHODE_L], ende["thompson"])
c1, c2, c3, c4 = st.columns(4)
for spalte, m in zip((c1, c2, c3), METHODEN):
    spalte.metric(f"Regret: {NAMEN[m]}", ev.zahl(mittel[m][0]), delta=f"± {ev.zahl(mittel[m][1])}", delta_color="off")
c4.metric("Läufe, in denen LinUCB besser ist", f"{anzahl_siege} von {settings.laeufe}", delta="als Thompson ohne Kontext", delta_color="off")
kind, text = ev.verdict_lohnt(anzahl_siege, settings.laeufe, mittel[METHODE_L][0], mittel["thompson"][0], settings.T, r_fest)
getattr(st, kind)(text)
if settings.alpha < 1.0:
    st.caption("α = 0,5 erkundet weniger. In der Tabelle (50 Läufe, T = 10 000, Zufalls-Seed 1) streut es in allen 15 Welten stärker über die Läufe als α = 1 und liegt in 13 von 15 im Mittel höher.")

st.markdown("---")

# --- 3. Gegenprobe Zerlegung --------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Gegenprobe: Wie viel holt eine grobe Zerlegung?")
info = ev.anteil_zerlegung(ende["thompson"], ende[METHODE_Z], ende[METHODE_L])
kind, text = ev.verdict_zerlegung(info, settings.G, mittel[METHODE_L][0], mittel["thompson"][0], mittel[METHODE_Z][0], r_fest)
getattr(st, kind)(text)
st.caption("Anteil = (Regret ohne Kontext − Regret der Zerlegung) geteilt durch (Regret ohne Kontext − Regret von LinUCB), über die Mittel der Läufe. 100 % hieße: so gut wie LinUCB.")

a1, a2 = st.columns(2)
with a1:
    st.markdown(f"**Anteil gegen die Zahl der Gruppen** (Tabelle: {C.TABELLE_LAEUFE} Läufe, T = {ev.zahl(C.TABELLE_T, 0)}, α = 1)")
    tab_zeile = ev.zellen_auswertung(settings.welt)
    if tab_zeile["anteile"][C.G_DEFAULT]["ok"]:
        st.plotly_chart(build_anteile(C.G_WERTE, [tab_zeile["anteile"][g]["anteil"] for g in C.G_WERTE], [tab_zeile["anteile"][g]["se"] for g in C.G_WERTE], settings.G),
                        width="stretch", key="anteile")
    else:
        st.info("In dieser Welt liegt LinUCB nicht messbar vor Thompson ohne Kontext; dann gibt es keinen Vorsprung, den die Zerlegung einholen könnte.")
with a2:
    st.markdown("**Was auf lange Sicht übrig bleibt: Regret je Runde**")
    steigung = ev.spaete_steigung(marken, laeufe_r[METHODE_L][1].mean(axis=1), settings.T)
    st.plotly_chart(build_raten(["nur eine Station", f"{settings.G} Gruppen", "LinUCB (gemessen)"], [r_fest, r_g, steigung],
                                [C.FARBEN["thompson"], C.FARBEN["zerlegung"], C.FARBEN["linucb"]]), width="stretch", key="raten")
    st.caption("„Nur eine Station“ und „Gruppen“ sind Eigenschaften der Welt: was fehlt, selbst wenn man die beste Station (je Gruppe) schon kennt. Bei LinUCB ist es die gemessene Steigung in der zweiten Hälfte des Laufs.")

st.markdown("---")

# --- 4. Gegenfall ---------------------------------------------------------------------------------------------------------------------------------

st.subheader("🧯 Gegenfall: Der Kontext ändert nichts")
st.markdown(
    "Ändert der Kontext die beste Station nie (s = 0, oder s klein gegen den Vorsprung δ), dann hat LinUCB nichts zu gewinnen und muss trotzdem mehr Parameter lernen. "
    f"Die Werte aus der Tabelle ({C.TABELLE_LAEUFE} Läufe, T = {ev.zahl(C.TABELLE_T, 0)}; Preset „Gegenfall“ lädt die erste Zeile):"
)
gegenfaelle = (0, 1, 10)
zeilen = []
for i in gegenfaelle:
    z = ev.zellen_auswertung(i)
    th = z["mittel"]["thompson"][0]
    zeilen.append({"Welt": C.WELT_NAMEN[i], "Thompson ohne Kontext": ev.zahl(th), "Zerlegung G = 5": ev.zahl(z["mittel"]["z5"][0]), "LinUCB α = 1": ev.zahl(z["mittel"]["linucb10"][0]),
                   "LinUCB / Thompson": ev.zahl(z["mittel"]["linucb10"][0] / th, 2) + "-fach", "Zerlegung / Thompson": ev.zahl(z["mittel"]["z5"][0] / th, 2) + "-fach"})
st.dataframe(zeilen, hide_index=True, width="stretch")
st.caption("Auch die Zerlegung kostet dann mehr als Thompson ohne Kontext: Jede Gruppe lernt für sich und sieht nur einen Teil der Runden.")

st.markdown("---")

# --- 5. Alle Welten -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🗺️ Die fünfzehn gemessenen Welten")
st.caption(f"Je {C.TABELLE_LAEUFE} Läufe, T = {ev.zahl(C.TABELLE_T, 0)}, Zufalls-Seed {C.SEED_DEFAULT}, α = 1, lineares Thompson mit v = 0,5. Die gewählte Welt ist mit ▶ markiert. "
           "Spalte „r_fest·T“: was die beste feste Station in 10 000 Runden verschenkt.")
alle = []
for i in range(len(C.WELTEN)):
    z = ev.zellen_auswertung(i)
    ant = z["anteile"][C.G_DEFAULT]
    alle.append({"": "▶" if i == settings.welt else "", "Welt": C.WELT_NAMEN[i], "r_fest·T": ev.zahl(z["raten"]["fest"] * C.TABELLE_T, 0), "Thompson": ev.zahl(z["mittel"]["thompson"][0]),
                 "Zerlegung G = 5": ev.zahl(z["mittel"]["z5"][0]), "LinUCB": ev.zahl(z["mittel"]["linucb10"][0]), "lineares Thompson": ev.zahl(z["mittel"]["lints05"][0]),
                 "LinUCB besser in": f"{z['siege']} von {z['laeufe']}", "Urteil": z["urteil"], "Anteil G = 5": ev.prozent(ant["anteil"]) if ant["ok"] else "–"})
st.dataframe(alle, hide_index=True, width="stretch", height=35 * (len(alle) + 1) + 3)
st.markdown(
    f"""
**Eine nachträglich beschriebene Faustregel** (keine Herleitung): In den neun Welten mit gleichmäßiger Verteilung und Vorsprung δ = 0,1 hat LinUCB im Mittel genau dann weniger Regret als Thompson ohne Kontext, wenn
r_fest·T größer ist als das, was LinUCB ohne jede Kontextwirkung (s = 0) mehr kostet: {ev.zahl(ev.mehrkosten_ohne_kontext(2), 0)} bei der Tageszeit, {ev.zahl(ev.mehrkosten_ohne_kontext(5), 0)} bei fünf Merkmalen.
Die beiden Welten mit s = 0 liefern diese Schwelle selbst und zählen nicht als Prüfung; geprüft ist die Regel an den sieben übrigen.
"""
)

st.markdown("---")

# --- Von Hand -------------------------------------------------------------------------------------------------------------------------------------

with st.expander("🧮 Beispiel von Hand: zwei Stationen, Vormittag und Nachmittag"):
    st.markdown(
        r"""
**Welt:** Zwei Stationen A und B, Kontext $x = +1$ (vormittags) oder $-1$ (nachmittags), je mit Wahrscheinlichkeit $\tfrac12$.

| | vormittags | nachmittags | im Mittel |
|---|---|---|---|
| A | 4/5 | 2/5 | 3/5 |
| B | 1/2 | 3/5 | 11/20 |

* Wer den Kontext kennt, wählt vormittags A und nachmittags B: $\tfrac12\cdot\tfrac45 + \tfrac12\cdot\tfrac35 = \tfrac{7}{10}$.
* Die beste **feste** Station ist A mit $\tfrac35$. Wer den Kontext ignoriert, verliert also je Runde $\tfrac{7}{10}-\tfrac35 = \tfrac1{10}$: in 1000 Runden 100 Erfolge, egal wie gut er A schätzt.
* Eine **Zerlegung** in die beiden Kontexte verliert auf lange Sicht nichts.

**Ein Ridge-Schritt** (λ = 1, Merkmal (x, 1)): Station A wurde einmal vormittags gezogen und hatte Erfolg.

$$A = I + \phi\phi^\top = \begin{pmatrix}2&1\\1&2\end{pmatrix},\quad A^{-1} = \tfrac13\begin{pmatrix}2&-1\\-1&2\end{pmatrix},\quad \hat\theta = A^{-1}\phi = \left(\tfrac13,\ \tfrac13\right).$$

**LinUCB-Index mit α = 1:** vormittags $\tfrac23 + \sqrt{2/3} = 1{,}4832$; nachmittags $0 + \sqrt{2} = 1{,}4142$. Station B (noch nie gezogen) hat beide Male $\sqrt{2} = 1{,}4142$.
Vormittags gewinnt also A knapp; nachmittags steht es **unentschieden**, und der Zufall entscheidet. Die Tests rechnen diese Zahlen nach.
        """
    )

# --- Grenzen --------------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Das Modell stimmt** (Erfolgswahrscheinlichkeit linear im Kontext) | Alle Messungen hier sind modellrichtig. Was bei einer nichtlinearen Abhängigkeit passiert, die die Rangfolge ändert, ist hier nicht gemessen. | 🧭 Nachfolger: [Modellfehler](https://sebastianhanisch-kontext-modellfehler-demo.streamlit.app/) |
| **Der Kontext ändert die Rangfolge** | Ändert er sie nie, lohnt sich LinUCB in den gemessenen Welten nicht (Gegenfall oben). | – |
| **Kontexte unabhängig von den Wahlen** | Sonst ist „die beste Station je Runde“ kein sinnvoller Vergleich mehr. | – |
| **Theorie** | Für die Fassung von Li und Kollegen (2010, festes α) ist dort **keine** Regret-Schranke bewiesen. Bewiesen sind abgewandelte Verfahren (SupLinUCB, OFUL) unter linearer Abhängigkeit. | – |
| **Wenige Merkmale** | Gemessen sind 2 und 5 Merkmale. Größere d sind hier nicht gemessen. | – |
| **Konstante Welt** | Ändern sich die Stationen mit der Zeit, kann ein gelerntes Modell veralten; hier nicht gemessen. | [Bandit-Grundlagen](https://sebastianhanisch-bandit-demo.streamlit.app/) als Ausgangspunkt |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/lohnt-sich-die-tageszeit-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind Stationen, deren Erfolgswahrscheinlichkeit $p_k(x)$ linear vom Kontext $x$ abhängt. In jeder Runde sieht der Lerner $x_t$, wählt eine Station und beobachtet nur deren Ergebnis. Gesucht ist eine Wahlregel mit kleinem Regret $R_T$ gegenüber der besten Station je Kontext.

| Symbol | Bedeutung |
|---|---|
| $x_t$, $d$ | Kontext in Runde $t$, ein Vektor der Länge eins mit $d$ Einträgen |
| $k$, $a_t$ | Station; in Runde $t$ gewählte Station |
| $p_k(x)$ | Erfolgswahrscheinlichkeit der Station $k$ im Kontext $x$ |
| $s$, $\delta$ | Stärke der Kontextwirkung, Vorsprung der Station A |
| $\phi_t$ | Merkmalsvektor: Kontext mit angehängter Eins |
| $A_k$, $\hat\theta_k$ | Ridge-Statistik und geschätzte Koeffizienten der Station $k$ |
| $\alpha$ | Gewicht des Unsicherheitsbonus bei LinUCB |
| $r_{\text{fest}}$, $r_G$ | Regret je Runde der besten festen Station und der besten Wahl je Gruppe bei $G$ Gruppen |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/lohnt-sich-die-tageszeit-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Gegeben und gesucht.** In jeder Runde $t = 1, \dots, T$ sieht der Lerner den Kontext $x_t$ (Einheitsvektor, $d = 2$ oder $5$), wählt $a_t \in \{1,\dots,5\}$ und erhält $r_t \in \{0,1\}$ mit $P(r_t = 1) = p_{a_t}(x_t)$,
$p_k(x) = \mu_k + s\,\langle w_k, x\rangle$, $\lVert w_k\rVert = 1$. Gesucht ist eine Regel mit kleinem **Regret** $R_T = \sum_{t\le T} \big(\max_k p_k(x_t) - p_{a_t}(x_t)\big)$.

| Symbol | Bedeutung |
|---|---|
| $\phi_t = (x_t, 1)$ | Merkmalsvektor |
| $A_k, b_k$ | Ridge-Statistik der Station $k$ |
| $\lambda$, $\alpha$, $v$ | Ridge-Gewicht (= 1), Erkundungsfaktor, Streuung des linearen Thompson (= 0,5) |

**Ridge und Index.** Mit $A_k = \lambda I + \sum \phi\phi^\top$ und $b_k = \sum r\,\phi$ über die Runden, in denen $k$ gezogen wurde: $\hat\theta_k = A_k^{-1} b_k$ und
$$a_t = \arg\max_k \Big( \hat\theta_k^\top \phi_t + \alpha \sqrt{\phi_t^\top A_k^{-1} \phi_t} \Big).$$
**Sherman-Morrison:** nur die gezogene Station ändert sich,
$$(A + \phi\phi^\top)^{-1} = A^{-1} - \frac{A^{-1}\phi\,\phi^\top A^{-1}}{1 + \phi^\top A^{-1}\phi}.$$

**Zerlegung.** Die Kontexte werden in $G$ Gruppen geteilt; je Gruppe ein Thompson-Bandit mit Zählern $(S_{gk}, N_{gk})$ und Ziehung $\tilde p_{gk} \sim \text{Beta}(1 + S_{gk},\, 1 + N_{gk} - S_{gk})$.

**Raten.** $r_{\text{fest}} = E\big[\max_k p_k\big] - \max_k E[p_k]$ und $r_G = E\big[\max_k p_k\big] - \sum_g P(g) \max_k E[p_k \mid g]$.

**Literatur.** Für Algorithmus 1 von Li, Chu, Langford und Schapire (2010) ist im Text **keine** Regret-Schranke bewiesen. Bewiesen sind: SupLinUCB (Chu und Kollegen 2011), mit hoher Wahrscheinlichkeit
$O\big(\sqrt{Td\ln^3(KT\ln T/\delta)}\big)$, und OFUL (Abbasi-Yadkori, Pál und Szepesvári 2011), bis auf Logarithmen $\sqrt{T}\,d$; beide unter **linearer Realisierbarkeit** und weiteren Voraussetzungen.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
