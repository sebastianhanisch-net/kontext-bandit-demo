"""Gemeinsame Fixtures: die Mini-Instanz, an der jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b): zwei Stationen A, B, Kontext x = +1 (vormittags) oder -1 (nachmittags), je 1/2."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import kbd_threads  # noqa: E402,F401


@pytest.fixture
def hand():
    """P[Kontext, Station]: A = (4/5, 2/5), B = (1/2, 3/5). Zeile 0 vormittags (x = +1), Zeile 1 nachmittags (x = -1)."""
    return np.array([[0.8, 0.5], [0.4, 0.6]])
