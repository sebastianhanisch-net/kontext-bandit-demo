"""Erzeugt kbd_tabelle.json: alle fünfzehn gemessenen Welten, je 50 Läufe bei T = 10 000, mit zwei Zufalls-Seeds (der zweite als Gegenprobe).

Gerechnet wird mit denselben Funktionen wie in der App (kbd_algorithms, kbd_decompose). Aufruf im Ordner der Demo:
    python tools/kbd_tabellen.py [--prozesse 8]
Die Testsuite rechnet Stichproben davon nach (tests/test_tabelle.py)."""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import kbd_threads  # noqa: E402,F401
import numpy as np  # noqa: E402

import kbd_algorithms as A  # noqa: E402
import kbd_constants as C  # noqa: E402
import kbd_context as X  # noqa: E402
import kbd_decompose as D  # noqa: E402

SEEDS = (C.SEED_DEFAULT, C.SEED_GEGENPROBE)


def aufgabe(args):
    welt_i, seed, methode = args
    inst = X.baue_instanzen(X.Welt(*C.WELTEN[welt_i]), C.TABELLE_LAEUFE, seed)
    if methode == "raten":
        r = D.raten(inst)
        return welt_i, seed, methode, {str(k): [round(float(v), 6) for v in r[k]] for k in r}
    lauf = A.simuliere(inst, methode, C.TABELLE_T)
    zeilen = [int(np.where(lauf.marken == m)[0][0]) for m in C.TABELLE_MARKEN]
    return welt_i, seed, methode, [[round(float(v), 3) for v in lauf.regret[z]] for z in zeilen]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prozesse", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    args = ap.parse_args()
    aufgaben = [(w, s, m) for w in range(len(C.WELTEN)) for s in SEEDS for m in ("raten",) + C.TABELLE_METHODEN]
    welten = {X.Welt(*w).name: {str(s): {"regret": {}} for s in SEEDS} for w in C.WELTEN}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.prozesse) as pool:
        for k, (w, s, m, wert) in enumerate(pool.map(aufgabe, aufgaben, chunksize=1), 1):
            zelle = welten[X.Welt(*C.WELTEN[w]).name][str(s)]
            if m == "raten":
                zelle["raten"] = wert
            else:
                zelle["regret"][m] = wert
            if k % 30 == 0:
                print(f"{k}/{len(aufgaben)} nach {time.perf_counter() - t0:.0f} s", flush=True)
    daten = {"T": C.TABELLE_T, "laeufe": C.TABELLE_LAEUFE, "marken": list(C.TABELLE_MARKEN), "seeds": list(SEEDS), "methoden": list(C.TABELLE_METHODEN),
             "welten": {n: {s: {"raten": z["raten"], "regret": {m: z["regret"][m] for m in C.TABELLE_METHODEN}} for s, z in seeds.items()} for n, seeds in welten.items()}}
    (ROOT / "kbd_tabelle.json").write_text(json.dumps(daten, separators=(",", ":")), encoding="utf-8")
    print(f"fertig nach {time.perf_counter() - t0:.0f} s: {(ROOT / 'kbd_tabelle.json').stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
