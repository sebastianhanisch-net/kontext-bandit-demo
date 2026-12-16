"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, jedes Preset rechnet und zeigt das beschriebene Urteil."""

import pytest
from streamlit.testing.v1 import AppTest

import kbd_constants as C
import kbd_evaluation as ev
import kbd_presets as P
from pathlib import Path

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_every_preset_has_help_and_only_known_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_allowed():
    for name, preset in C.PRESETS.items():
        for key, wert in preset.items():
            state_key = P.PRESET_KEYS[key]
            assert P.begrenze(state_key, wert) == wert, (name, key)


def test_default_preset_equals_the_default_settings():
    preset = C.PRESETS[next(iter(C.PRESETS))]
    s = ev.Settings(**{"welt": preset.get("welt", C.WELT_DEFAULT)})
    assert s == ev.Settings()


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_begrenze_rastet_ein():
    assert P.begrenze("t_slider", 2600) == 3000 and P.begrenze("t_slider", -5) == 500 and P.begrenze("laeufe_slider", 13) == 15
    assert P.begrenze("g_select", 100) == 12 and P.begrenze("welt_select", -1) == 0 and P.begrenze("alpha_select", float("inf")) == C.ALPHA_DEFAULT


@pytest.mark.parametrize("name,urteil,zerlegung", [
    ("Standardfall: Tageszeit ändert die Rangfolge", "success", "mehr als die Hälfte"),
    ("Gegenfall: Kontext ändert nichts", "warning", "keinen Vorsprung"),
    ("Starker Kontext", "success", "mehr als die Hälfte"),
    ("Stoßzeiten", "success", "mehr als die Hälfte"),
    ("Fünf Merkmale: Zerlegung holt wenig", "success", "weniger als die Hälfte"),
])
def test_jedes_preset_zeigt_das_beschriebene_urteil(name, urteil, zerlegung):
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    elemente = {"success": at.success, "warning": at.warning}[urteil]
    assert any("LinUCB" in e.value and "Der Kontext" in e.value and "lohn" in e.value for e in elemente), [e.value for e in at.success] + [e.value for e in at.warning]
    alle = [e.value for e in (*at.success, *at.info, *at.warning)]
    assert any(zerlegung in t for t in alle), alle
