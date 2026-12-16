"""Die vorgerechnete Tabelle: Aufbau und Stichproben, neu gerechnet mit denselben Funktionen. Kein Bitvergleich: Umkehrfunktionen und lineare Algebra können je Plattform in der letzten Stelle
abweichen. Fällt dadurch an einer Stelle die Wahl anders aus, läuft dieser eine Lauf auseinander. Verlangt wird deshalb: die meisten Läufe stimmen eng überein, und das Mittel liegt nah."""

import numpy as np
import pytest

import kbd_algorithms as A
import kbd_constants as C
import kbd_context as X
import kbd_decompose as D
import kbd_evaluation as ev


def test_tabelle_hat_alle_welten_seeds_verfahren_und_marken():
    t = ev.tabelle()
    assert t["T"] == 10000 and t["laeufe"] == 50 and t["marken"] == list(C.TABELLE_MARKEN) and t["seeds"] == [1, 2]
    assert set(t["welten"]) == {X.Welt(*w).name for w in C.WELTEN}
    for name, seeds in t["welten"].items():
        for s, z in seeds.items():
            assert set(z["regret"]) == set(C.TABELLE_METHODEN) and set(z["raten"]) == {"fest", "2", "3", "5", "8", "12"}, (name, s)
            for m, werte in z["regret"].items():
                a = np.array(werte)
                assert a.shape == (6, 50) and np.all(np.diff(a, axis=0) >= -1e-9) and a.min() >= -1e-9, (name, s, m)


def _passt(neu, alt, rtol, atol, anteil=0.75):
    """Mindestens `anteil` der Läufe stimmen eng überein (dieselbe Rechnung), und die Mittel liegen höchstens 4 Standardfehler auseinander."""
    nah = np.isclose(neu, alt, rtol=rtol, atol=atol)
    assert nah.mean() >= anteil, (neu, alt)
    assert float(np.mean(neu)) == pytest.approx(float(np.mean(alt)), abs=4 * ev.mittel_se(alt)[1] + atol)


@pytest.mark.parametrize("welt_i,methode", [(3, "thompson"), (3, "linucb10"), (3, "z5"), (12, "linucb10"), (8, "lints05"), (0, "ucb1"), (13, "z12"), (5, "zucb5"), (9, "linucb05")])
def test_stichprobe_tabelle_gegen_neurechnung(welt_i, methode):
    inst = X.baue_instanzen(X.Welt(*C.WELTEN[welt_i]), 8, C.SEED_DEFAULT)
    lauf = A.simuliere(inst, methode, 1000)
    neu = lauf.regret[-1]
    alt = ev.zellen_regret(welt_i, methode, 1000)[:8]
    _passt(neu, alt, 0.02, 1.0)


def test_stichprobe_volle_laenge():
    inst = X.baue_instanzen(X.Welt(*C.WELTEN[3]), 50, C.SEED_DEFAULT)
    lauf = A.simuliere(inst, "linucb10", 10000)
    alt = ev.zellen_regret(3, "linucb10")
    _passt(lauf.regret[-1], alt, 0.05, 5.0)


@pytest.mark.parametrize("welt_i", [2, 8, 12, 14])
def test_raten_stichprobe(welt_i):
    inst = X.baue_instanzen(X.Welt(*C.WELTEN[welt_i]), 50, C.SEED_GEGENPROBE)
    r = D.raten(inst)
    for k in ("fest", 2, 5, 12):
        np.testing.assert_allclose(r[k], ev.zelle(welt_i, C.SEED_GEGENPROBE)["raten"][str(k)], atol=2e-6)


def test_app_laeufe_sind_die_ersten_laeufe_der_tabelle():
    """Die App rechnet 20 Läufe mit Seed 1: dieselben wie die ersten 20 der Tabelle (50 Läufe)."""
    inst = X.baue_instanzen(X.Welt(*C.WELTEN[3]), C.LAEUFE_DEFAULT, C.SEED_DEFAULT)
    for m in ("thompson", "z5", "linucb10"):
        lauf = A.simuliere(inst, m, 2000)
        _passt(lauf.regret[-1], ev.zellen_regret(3, m, 2000)[:20], 0.01, 0.5)
