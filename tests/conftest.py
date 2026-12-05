import numpy as np
import pytest

from carsynth.testing import synth_engine as se

SR = se.SR


def steady_loop(engine="i4", rpm=3000.0, load=0.5, position="exhaust", seconds=2.2, seed=5):
    """A near-ideal loop cut from a perfectly steady simulated engine."""
    y = se.render_steady(engine, rpm, load, position, dur=seconds + 2.0, seed=seed, wander=0.0).audio[SR // 2:].astype(float)
    cyc = 120.0 / rpm * SR
    n_cycles = int(seconds * SR / cyc)
    n = int(round(n_cycles * cyc))
    k = int(4 * cyc)
    loop = y[:n].copy()
    f = np.linspace(0, 1, k)
    loop[:k] = loop[:k] * f + y[n:n + k] * (1 - f)
    return loop, n_cycles


@pytest.fixture(scope="session")
def good_loop():
    return steady_loop()
