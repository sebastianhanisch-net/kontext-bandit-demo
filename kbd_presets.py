"""Permalink (Begrenzen/Einrasten), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio)."""

import math
import random
from dataclasses import dataclass

import streamlit as st

import kbd_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    werte: tuple = ()          # nicht leer: nur diese Werte sind erlaubt (der nächstliegende gilt)


SETTING_SPECS = {
    "welt_select": SettingSpec("welt", int, C.WELT_DEFAULT, 0, len(C.WELTEN) - 1),
    "g_select": SettingSpec("g", int, C.G_DEFAULT, C.G_WERTE[0], C.G_WERTE[-1], C.G_WERTE),
    "alpha_select": SettingSpec("alpha", float, C.ALPHA_DEFAULT, C.ALPHA_WERTE[0], C.ALPHA_WERTE[-1], C.ALPHA_WERTE),
    "t_slider": SettingSpec("t", int, C.T_DEFAULT, C.T_WERTE[0], C.T_WERTE[-1], C.T_WERTE),
    "laeufe_slider": SettingSpec("laeufe", int, C.LAEUFE_DEFAULT, C.LAEUFE_MIN, C.LAEUFE_MAX),
    "seed_input": SettingSpec("seed", int, C.SEED_DEFAULT, 0, C.SEED_MAX),
}
PRESET_KEYS = {"welt": "welt_select", "g": "g_select", "alpha": "alpha_select", "t": "t_slider", "laeufe": "laeufe_slider", "seed": "seed_input"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def begrenze(state_key: str, value):
    """Wert auf die Reglergrenzen begrenzen und auf erlaubte Werte bzw. die Schrittweite einrasten."""
    spec = SETTING_SPECS[state_key]
    if isinstance(value, float) and not math.isfinite(value):
        return spec.default
    value = max(spec.lo, min(spec.hi, value))
    if spec.werte:
        value = min(spec.werte, key=lambda w: (abs(w - value), w))
    elif state_key == "laeufe_slider":
        value = spec.lo + round((value - spec.lo) / C.LAEUFE_SCHRITT) * C.LAEUFE_SCHRITT
    return spec.caster(value)


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die erlaubten Werte begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError, OverflowError):
                continue
            st.session_state[state_key] = begrenze(state_key, value)
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler: ein Preset ohne Eintrag für einen Regler meint dessen Standardwert (wie `aktives_preset`)."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None (zustandslos)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
