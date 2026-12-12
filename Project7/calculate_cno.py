"""Compare a conditional link model with a rendered RF waterfall estimate.
No audio SNR is labeled as RF C/N0. Pixel calibration is specific to the pinned PNG.
"""

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from fetch_metop import DATA
from process_metop import C


def predict(d, fc, tx_w=5, gt_dB=-27, loss_dB=3):
    # Unity spacecraft gain and hypothetical receiving system. See README.
    fspl = 20 * np.log10(4 * np.pi * d * fc / C)
    return fspl, 10 * np.log10(tx_w) - fspl + gt_dB - loss_dB + 228.6


def pixels():
    im = np.asarray(Image.open(DATA / "waterfall.png").convert("RGB"))
    if im.shape != (1603, 823, 3):
        raise ValueError("Unknown waterfall layout")
    # Read the actual color key. Tick centres -30 and -90 dB at y=199 and 1412.
    rows = np.arange(12, 1549)
    key = cKDTree(im[rows, 740].astype(float))
    patch = im[12:1549, 68:685].astype(float)
    _, index = key.query(patch.reshape(-1, 3))
    db = -30 - (rows[index].reshape(patch.shape[:2]) - 199) * 60 / 1213
    freq = (np.arange(68, 685) - 376) * 60000 / 560
    time = (1550 - rows) * 800 / (1550 - 259)
    return time, freq, 10 ** (db / 10)


def estimate(obs, g):
    t, f, p = pixels()

    # Compare identical columns with quiet ends to account for receiver passband.
    # Relative power scale cancels if the same RF gain holds throughout.
    def excess(start, stop, width, quiet):
        cols = np.abs(f) <= width / 2
        noise = p[quiet][:, cols].mean()
        received = p[(t >= start) & (t < stop)][:, cols].mean()
        ratio = received / noise - 1
        if ratio <= 0:
            return np.nan
        return 10 * np.log10(ratio * cols.sum() * np.diff(f).mean())

    data = []
    early = t < 35
    late = t > 920
    for k in range(50, 900, 10):
        d = np.interp(k + 5, g["t_s"], g["range_m"])
        fspl, model = predict(d, obs["observation_frequency"])
        values = [
            excess(k, k + 10, w, mask)
            for w, mask in [
                (40000, early | late),
                (32000, early | late),
                (46000, early | late),
                (40000, early),
                (40000, late),
            ]
        ]
        data.append([k + 5, d / 1000, fspl, model, *values])
    return np.array(data)
