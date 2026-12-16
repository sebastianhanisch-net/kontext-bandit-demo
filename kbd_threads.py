"""Ein Thread für die lineare Algebra (vor numpy importieren): LinTS löst je Schritt viele kleine 3 x 3- bzw. 6 x 6-Zerlegungen, Mehrfädigkeit kostet dort mehr, als sie bringt."""

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")           # wirkt, wenn numpy noch nicht geladen ist

try:                                            # wirkt auch, wenn numpy schon geladen ist (Streamlit, pytest)
    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=1)
except ImportError:                             # ohne threadpoolctl bleibt es bei den Umgebungsvariablen
    pass
