"""Independent station-product comparison. Alignment is fitted only on early rows."""

import numpy as np
from PIL import Image
from fetch_metop import DATA
from demodulate_apt import channels, decode


def compare(r, m):
    ref = np.array(Image.open(DATA / "station.png").convert("L"))

    def score(i, j, rows, channel, step=1):
        a = channels(r)[channel][rows, 8:-8:step]
        b = channels(ref)[channel][rows + i, 8 + j : 909 - 8 + j : step]
        return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])

    good = np.flatnonzero(m[:, 4])
    train = good[(good >= 350) & (good < 750)][::3]
    test = good[(good >= 800) & (good < 1550)]
    if min(len(train), len(test)) < 50:
        raise ValueError("Too few accepted rows for this reference comparison")
    _, dy, dx = max(
        (score(i, j, train, 1, 6), i, j) for i in range(-12, 13) for j in range(-4, 5)
    )
    return dict(
        dy=dy,
        dx=dx,
        test_lines=len(test),
        r_A=score(dy, dx, test, 0),
        r_B=score(dy, dx, test, 1),
        wrong_row_B=score(dy + 100, dx, test, 1),
    )


def noise_control():
    x = np.random.default_rng(7).normal(size=16640 * 30).astype("float32")
    try:
        decode(x)
    except ValueError as e:
        if "clock" in str(e) or "sustained" in str(e):
            return str(e)
        raise
    raise AssertionError("Noise produced a false lock")
