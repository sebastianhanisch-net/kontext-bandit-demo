"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go

import kbd_constants as C
import kbd_context as X

STRICHE = ("solid", "dash", "dot", "dashdot", "longdash")


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=340):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def _rgba(hex_farbe: str, a: float) -> str:
    h = hex_farbe.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def build_tageszeit(inst: X.Instanzen, lauf: int = 0):
    """d = 2: Erfolgswahrscheinlichkeit jeder Station über die Tageszeit; die jeweils beste Station als dicke Linie darüber."""
    stunden = np.linspace(0.0, 24.0, 289)
    phi = stunden / 24.0 * 2.0 * np.pi
    P = inst.probs_punkte(lauf, np.stack([np.cos(phi), np.sin(phi)], axis=1))
    fig = go.Figure()
    for k in range(C.K):
        fig.add_trace(go.Scatter(x=stunden, y=P[:, k], mode="lines", name=f"Station {C.STATION_NAMEN[k]}", line=dict(color=C.STATION_FARBEN[k], width=2, dash=STRICHE[k]),
                                 hovertemplate="%{x:.1f} Uhr: %{y:.2f}<extra></extra>"))
    beste = P.argmax(axis=1)
    fig.add_trace(go.Scatter(x=stunden, y=P.max(axis=1), mode="markers", marker=dict(size=7, color=[C.STATION_FARBEN[b] for b in beste], symbol="square"),
                             name="beste Station", hovertext=[f"beste: {C.STATION_NAMEN[b]}" for b in beste], hoverinfo="text"))
    if inst.welt.dist == "spitzen":
        for h in (8, 17):
            fig.add_vline(x=h, line_dash="dot", line_color="rgba(120,120,120,0.8)", annotation_text=f"{h} Uhr", annotation_position="top")
    fig.update_xaxes(title_text="Tageszeit (Uhr)", range=[0, 24], dtick=4)
    fig.update_yaxes(title_text="Erfolgswahrscheinlichkeit")
    return _base(fig, 360)


def stunden_anteile(phi: np.ndarray, wahlen: np.ndarray, faecher: int = 24) -> np.ndarray:
    """Anteil der Wahlen je Station und Stunde: phi (R,) Winkel, wahlen (R,) Stationen -> (K, faecher); Stunden ohne Kontext ergeben NaN."""
    stunde = np.minimum((phi / (2.0 * np.pi) * faecher).astype(int), faecher - 1)
    zaehler = np.zeros((C.K, faecher))
    np.add.at(zaehler, (wahlen.astype(int), stunde), 1.0)
    summe = zaehler.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(summe > 0, zaehler / summe, np.nan)


def build_wahlen_stunden(anteile: np.ndarray, beste: np.ndarray):
    """Heatmap Station x Stunde: wie oft wurde die Station gewählt? Schwarzer Rahmen: die beste Station dieser Stunde."""
    stunden = np.arange(anteile.shape[1]) + 0.5
    fig = go.Figure()
    fig.add_trace(go.Heatmap(z=anteile, x=stunden, y=list(C.STATION_NAMEN), zmin=0, zmax=1, colorscale="Blues", colorbar=dict(title=dict(text="Anteil", side="top"), thickness=10),
                             hovertemplate="%{x} Uhr, Station %{y}: %{z:.0%}<extra></extra>", xgap=1, ygap=1))
    fig.add_trace(go.Scatter(x=stunden, y=[C.STATION_NAMEN[b] for b in beste], mode="markers", marker=dict(symbol="square-open", size=14, color="#14233B", line=dict(width=2)),
                             name="beste Station", hoverinfo="skip"))
    fig.update_xaxes(title_text="Tageszeit (Uhr)", dtick=4, range=[0, 24])
    fig.update_yaxes(title_text="Station", autorange="reversed")
    return _base(fig, 300)


def build_wahlen_balken(anteile: dict, namen: dict):
    """d = 5: Anteil jeder Station an den Wahlen, je Verfahren, daneben der Anteil der Kontexte, in denen sie die beste ist."""
    fig = go.Figure()
    for schluessel, werte in anteile.items():
        fig.add_trace(go.Bar(x=list(C.STATION_NAMEN), y=werte, name=namen[schluessel]))
    fig.update_xaxes(title_text="Station", type="category")
    fig.update_yaxes(title_text="Anteil", tickformat=".0%", range=[0, 1])
    fig.update_layout(barmode="group")
    return _base(fig, 320)


def build_regret(kurven: dict, marken: np.ndarray, namen: dict, farben: dict):
    """Mittleres kumuliertes Regret mit Standardfehlerband; kurven[m] = (len(marken), Läufe)."""
    fig = go.Figure()
    for m, werte in kurven.items():
        mittel = werte.mean(axis=1)
        se = werte.std(axis=1, ddof=1) / np.sqrt(werte.shape[1]) if werte.shape[1] > 1 else np.zeros(len(marken))
        x = np.concatenate([[0], marken])
        oben = np.concatenate([[0], mittel + se])
        unten = np.concatenate([[0], mittel - se])
        fig.add_trace(go.Scatter(x=np.concatenate([x, x[::-1]]), y=np.concatenate([oben, unten[::-1]]), fill="toself", fillcolor=_rgba(farben[m], 0.18),
                                 line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=np.concatenate([[0], mittel]), mode="lines", name=namen[m], line=dict(color=farben[m], width=2.6),
                                 hovertemplate="Runde %{x}: %{y:.1f}<extra></extra>"))
    fig.update_xaxes(title_text="Runde")
    fig.update_yaxes(title_text="kumuliertes Regret", rangemode="tozero")
    return _base(fig, 380)


def build_anteile(gs, anteile, ses, gewaehlt):
    """Anteil des Vorsprungs von LinUCB, den die Zerlegung einholt, gegen die Zahl der Gruppen."""
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[str(g) for g in gs], y=anteile, error_y=dict(type="data", array=ses, visible=True),
                         marker=dict(color=[C.FARBEN["zerlegung"] if g == gewaehlt else "rgba(230,126,34,0.45)" for g in gs]),
                         hovertemplate="G = %{x}: %{y:.0%}<extra></extra>", showlegend=False))
    fig.add_hline(y=1.0, line_dash="dot", line_color="rgba(47,107,101,0.9)", annotation_text="LinUCB", annotation_position="top left")
    fig.add_hline(y=0.0, line_color="rgba(120,120,120,0.9)")
    fig.update_xaxes(title_text="Zahl der Gruppen G", type="category")
    fig.update_yaxes(title_text="Anteil des Vorsprungs", tickformat=".0%")
    return _base(fig, 320)


def build_raten(namen, werte, farben):
    """Regret je Runde auf lange Sicht: nur eine Station, G Gruppen (mit bekannten besten Stationen), LinUCB (gemessene späte Steigung)."""
    fig = go.Figure()
    fig.add_trace(go.Bar(x=namen, y=werte, marker=dict(color=farben), hovertemplate="%{x}: %{y:.4f} je Runde<extra></extra>", showlegend=False))
    fig.update_xaxes(type="category")
    fig.update_yaxes(title_text="Regret je Runde", rangemode="tozero")
    return _base(fig, 320)
