"""End-to-end Smoke-Test via Streamlits AppTest: Standard, jeder Button, jeder Regler an Minimum und Maximum, jede der fünfzehn Welten, alle Minima und alle Maxima zugleich."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import kbd_constants as C

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            slider.set_value(int(slider.min if edge == "min" else slider.max)).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


@pytest.mark.parametrize("state_key,werte", [("t_slider", (C.T_WERTE[0], C.T_WERTE[-1])), ("g_select", (C.G_WERTE[0], C.G_WERTE[-1])),
                                             ("alpha_select", C.ALPHA_WERTE), ("seed_input", (0, C.SEED_MAX))])
def test_jede_auswahl_an_den_raendern(state_key, werte):
    for wert in werte:
        at = _fresh_app()
        art = {"t_slider": "select_slider", "seed_input": "number_input"}.get(state_key, "selectbox")
        getattr(at.sidebar, art)(key=state_key).set_value(wert).run(timeout=TIMEOUT)
        assert not at.exception, (state_key, wert, [str(e) for e in at.exception])


@pytest.mark.parametrize("welt", range(len(C.WELTEN)))
def test_jede_welt_laeuft_durch(welt):
    at = _fresh_app()
    at.sidebar.selectbox(key="welt_select").set_value(welt)
    at.sidebar.slider(key="laeufe_slider").set_value(C.LAEUFE_MIN)
    at.sidebar.select_slider(key="t_slider").set_value(1000)
    at.run(timeout=TIMEOUT)
    assert not at.exception, (welt, [str(e) for e in at.exception])


def test_alle_regler_zugleich_am_minimum_und_am_maximum():
    for welt, kante in ((0, "min"), (len(C.WELTEN) - 1, "max")):
        at = _fresh_app()
        hoch = kante == "max"
        at.sidebar.selectbox(key="welt_select").set_value(welt)
        at.sidebar.selectbox(key="g_select").set_value(C.G_WERTE[-1] if hoch else C.G_WERTE[0])
        at.sidebar.selectbox(key="alpha_select").set_value(C.ALPHA_WERTE[-1] if hoch else C.ALPHA_WERTE[0])
        at.sidebar.select_slider(key="t_slider").set_value(C.T_WERTE[-1] if hoch else C.T_WERTE[0])
        at.sidebar.slider(key="laeufe_slider").set_value(C.LAEUFE_MAX if hoch else C.LAEUFE_MIN)
        at.sidebar.number_input(key="seed_input").set_value(C.SEED_MAX if hoch else 0)
        at.run(timeout=TIMEOUT)
        assert not at.exception, (kante, [str(e) for e in at.exception])


def test_die_seite_zeigt_alle_abschnitte_und_verdikte():
    at = _fresh_app()
    markdown = " ".join(m.value for m in at.markdown)
    assert "## 1️⃣ Ein Lauf" in markdown
    koepfe = [s.value for s in at.subheader]
    for kopf in ("🔬 Experiment: Lohnt sich der Kontext?", "🔬 Gegenprobe: Wie viel holt eine grobe Zerlegung?", "🧯 Gegenfall: Der Kontext ändert nichts",
                 "🗺️ Die fünfzehn gemessenen Welten", "🚧 Wo die Annahmen enden"):
        assert kopf in koepfe
    assert [e.label for e in at.expander if e.label == "📐 Mathematische Formulierung"]
    assert len(at.metric) == 7 and len(at.success) + len(at.info) + len(at.warning) >= 2
    assert "kontext-modellfehler-demo" in markdown


def test_permalink_wird_uebernommen_und_begrenzt():
    at = AppTest.from_file(APP_PATH)
    at.query_params["welt"] = "99"
    at.query_params["t"] = "2600"
    at.query_params["laeufe"] = "13"
    at.query_params["g"] = "7"
    at.query_params["alpha"] = "nan"
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert at.sidebar.selectbox(key="welt_select").value == len(C.WELTEN) - 1
    assert at.sidebar.select_slider(key="t_slider").value == 3000
    assert at.sidebar.slider(key="laeufe_slider").value == 15
    assert at.sidebar.selectbox(key="g_select").value == 8
    assert at.sidebar.selectbox(key="alpha_select").value == C.ALPHA_DEFAULT
