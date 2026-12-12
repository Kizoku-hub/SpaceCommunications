"""NOAA KLM section 4.2.3. A one-off correlation maximum never constitutes lock."""

import numpy as np
from scipy import signal, ndimage
from process_metop import FS

LINE = FS // 2
SPW = FS // 4160


def envelope(x):
    bp = signal.butter(5, [380, 4460], btype="bandpass", fs=FS, output="sos").astype(
        "float32"
    )
    lp = signal.butter(5, 2050, fs=FS, output="sos").astype("float32")
    y = np.empty_like(x)
    for i in range(0, len(x), 30 * FS):
        j = min(len(x), i + 30 * FS)
        lo = max(0, i - FS)
        b = signal.sosfiltfilt(bp, x[lo : j + FS])
        amp = np.abs(signal.hilbert(b))
        y[i:j] = signal.sosfiltfilt(lp, amp)[i - lo : j - lo]
    return y


def marker(period, width):
    words = np.zeros(39)
    for i in range(7):
        words[4 + i * period : 4 + i * period + width] = 1
    ref = ndimage.gaussian_filter1d(np.repeat(words, SPW), 1.45)
    return (ref - ref.mean()) / np.linalg.norm(ref - ref.mean())


def ncc(x, ref):
    n = len(ref)
    corr = signal.correlate(x, ref, mode="valid", method="direct")
    s = np.r_[0.0, np.cumsum(x, dtype=float)]
    q = np.r_[0.0, np.cumsum(x * x, dtype=float)]
    energy = q[n:] - q[:-n] - (s[n:] - s[:-n]) ** 2 / n
    return corr / np.sqrt(np.maximum(energy, 1e-12))


def decode(x, threshold=0.65):
    amp = envelope(x)
    a, b = marker(4, 2), marker(5, 3)
    # Estimate the common phase of the 0.5 s clock from both sync markers.
    # Use batches to bound memory. Circular averaging handles wraparound.
    n = len(amp) // LINE - 1
    if n < 20:
        raise ValueError("Insufficient recording")

    def batches():
        for i in range(0, n, 100):
            k = min(100, n - i)
            z = amp[i * LINE : (i + k + 1) * LINE]
            A = ncc(z[: k * LINE + len(a) - 1], a)
            B = ncc(z[LINE // 2 : LINE // 2 + k * LINE + len(b) - 1], b)
            yield i, A.reshape(k, -1), B.reshape(k, -1)

    peaks = []
    for i, A, B in batches():
        score = (A + B) / 2
        peaks.extend(np.argmax(score, axis=1)[score.max(1) >= threshold])
    phase = np.sum(np.exp(2j * np.pi * np.array(peaks) / LINE))
    if len(peaks) < 20 or abs(phase) < 0.6 * len(peaks):
        raise ValueError("No coherent APT line clock")
    origin = round(np.angle(phase) * LINE / (2 * np.pi)) % LINE
    # Follow small timing variations around this phase. Keep failed slots blank.
    lines = []
    metrics = []
    js = np.arange(origin - 140, origin + 141)
    for i, A, B in batches():
        for j, (aa, bb) in enumerate(zip(A, B)):
            pos = js[(js >= 0) & (js < LINE)]
            k = pos[np.argmax(aa[pos] + bb[pos])]
            start = (i + j) * LINE + k
            ok = min(aa[k], bb[k]) >= threshold
            metrics.append([start / FS, aa[k], bb[k], k, int(ok)])
            lines.append(amp[start : start + LINE].reshape(2080, SPW).mean(1))
    m = np.array(metrics)
    ok = m[:, 4] > 0
    if ok.sum() < 20 or np.max(np.convolve(ok.astype(int), np.ones(20), "valid")) < 16:
        raise ValueError("No sustained A/B sync")
    raw = np.array(lines)
    lo, hi = np.percentile(raw[ok], [1, 99])
    raster = np.clip((raw - lo) * 255 / max(hi - lo, 1e-9), 0, 255).astype("uint8")
    raster[~ok] = 0
    return raster, m


def channels(raster):
    return raster[:, 86:995], raster[:, 1126:2035]
