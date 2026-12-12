"""SGP4 pass model in SI units. The legacy name is retained for the group."""

from datetime import datetime, timezone
import numpy as np
from sgp4.api import Satrec, jday, SGP4_ERRORS
from scipy import signal, ndimage
import soundfile as sf
from fetch_metop import DATA

C = 299792458.0
FS = 16640  # 4 samples per APT word


def utc(text):
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("UTC offset is required")
    return dt.astimezone(timezone.utc)


def geometry(obs, t):
    start = utc(obs["start"])
    sat = Satrec.twoline2rv(obs["tle1"], obs["tle2"])
    if sat.satnum != obs["norad_cat_id"]:
        raise ValueError("TLE and observation mismatch")
    jd, fr = jday(
        start.year,
        start.month,
        start.day,
        start.hour,
        start.minute,
        start.second + start.microsecond / 1e6,
    )
    days = fr + np.asarray(t, dtype=float) / 86400
    err, r, v = sat.sgp4_array(np.full(days.shape, jd), days)
    if err.any():
        raise ValueError(SGP4_ERRORS[int(err.max())])
    # Approximate TEME to Earth-fixed conversion. UT1 ~ UTC, polar motion ignored.
    theta = np.deg2rad(
        (280.46061837 + 360.98564736629 * ((jd - 2451545.0) + days)) % 360
    )

    def rotate(a):
        x, y, z = a.T
        return 1000 * np.column_stack(
            (
                x * np.cos(theta) + y * np.sin(theta),
                y * np.cos(theta) - x * np.sin(theta),
                z,
            )
        )

    r = rotate(r)
    v = rotate(v) - np.cross([0, 0, 7.292115e-5], r)
    lat, lon = np.deg2rad([obs["station_lat"], obs["station_lng"]])
    h = obs["station_alt"]
    e2 = 6.69437999014e-3
    N = 6378137 / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    east = np.array([-np.sin(lon), np.cos(lon), 0])
    north = np.cross(up, east)
    station = (N + h) * up - [0, 0, N * e2 * np.sin(lat)]
    rho = r - station
    distance = np.linalg.norm(rho, axis=1)
    rate = (rho * v).sum(1) / distance
    return dict(
        t_s=t,
        az_deg=np.rad2deg(np.arctan2(rho @ east, rho @ north)) % 360,
        el_deg=np.rad2deg(np.arcsin((rho @ up) / distance)),
        range_m=distance,
        rate_mps=rate,
        rf_Hz=-rate * obs["observation_frequency"] / C,
        audio_Hz=-rate * 2400 / C,
    )


def read_audio():
    a, fs = sf.read(DATA / "pass.ogg", dtype="float32")
    if a.ndim != 1 or fs != 48000 or not np.isfinite(a).all():
        raise ValueError("Expected 48 kHz mono audio")
    return signal.resample_poly(a, 26, 75)


def correct_audio(x, g):
    """Emission time u=t-[range(t)-range(0)]/c. Invert this map for sampling."""
    t = g["t_s"]
    u = t - (g["range_m"] - g["range_m"][0]) / C
    y = np.empty(min(len(x), int(u[-1] * FS)), dtype="float32")
    # Cubic interpolation on the band-limited audio, in overlapping blocks.
    for i in range(0, len(y), FS * 10):
        j = min(i + FS * 10, len(y))
        idx = np.interp(np.arange(i, j) / FS, u, t) * FS
        lo = max(0, int(idx[0]) - 24)
        y[i:j] = ndimage.map_coordinates(
            x[lo : int(idx[-1]) + 25], [idx - lo], order=3, mode="nearest"
        )
    return y


def tone(x):
    """One complex coherent average per second, then local phase slope in 20 s."""
    mixer = np.exp(-2j * np.pi * 2400 * np.arange(FS) / FS)
    z = x[: len(x) // FS * FS].reshape(-1, FS) @ mixer
    centre = np.arange(10, len(z) - 10, 5)
    slopes = []
    for k in centre:
        phase = np.unwrap(np.angle(z[k - 10 : k + 10]))
        slopes.append(np.polyfit(np.arange(20), phase, 1)[0] / (2 * np.pi))
    f, p = signal.stft(
        z,
        fs=1,
        window="hann",
        nperseg=40,
        noverlap=35,
        nfft=512,
        return_onesided=False,
        boundary=None,
        padded=False,
    )[::2]
    return centre, np.array(slopes), np.fft.fftshift(f), np.fft.fftshift(abs(p), axes=0)
