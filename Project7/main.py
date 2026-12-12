"""Reproduce the published observation, from cached or downloaded data."""

import argparse, json, sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from PIL import Image
from fetch_metop import acquire, OUT, DATA
from process_metop import FS, geometry, read_audio, correct_audio, tone, utc
from demodulate_apt import decode, channels
from calculate_cno import estimate
from validate import compare, noise_control

plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.2,
        "font.size": 10,
        "lines.linewidth": 1.65,
    }
)
blue = "#1b426d"
teal = "#007d79"
orange = "#bf5229"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / (name + ".png"), dpi=190)
    plt.close(fig)


def csv(name, header, data):
    np.savetxt(
        OUT / (name + ".csv"),
        data,
        fmt="%.9g",
        delimiter=",",
        header=header,
        comments="",
    )


def rms(a):
    return np.sqrt(np.mean(a**2))


def main(offline=False):
    obs = acquire(offline)
    n = (utc(obs["end"]) - utc(obs["start"])).total_seconds()
    g = geometry(obs, np.arange(n + 1))
    csv("orbit", ",".join(g), np.column_stack(list(g.values())))
    t = g["t_s"]
    d = g["range_m"]
    rate = g["rate_mps"]
    metrics = dict(
        duration=sf.info(DATA / "pass.ogg").duration,
        peak_el=g["el_deg"].max(),
        peak_time=t[np.argmax(g["el_deg"])],
        closest_km=d.min() / 1000,
        start_km=d[0] / 1000,
        end_km=d[-1] / 1000,
        rf_start=g["rf_Hz"][0],
        rf_end=g["rf_Hz"][-1],
        rate_check_mps=rms((np.gradient(d) - rate)[1:-1]),
    )
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.4), sharex=True)
    for ax, y, label in zip(
        axes.flat,
        [g["el_deg"], g["az_deg"], d / 1000, g["rf_Hz"] / 1000],
        [
            "Elevation (°)",
            "Azimuth (°)",
            "Slant range (km)",
            "Predicted RF Doppler (kHz)",
        ],
    ):
        ax.plot(t, y, color=blue)
        ax.set_ylabel(label)
    for ax in axes[1]:
        ax.set_xlabel("Seconds from scheduled start")
    save(fig, "geometry")
    print("Orbit complete. Reading archived audio.", flush=True)
    x = read_audio()
    y = correct_audio(x, g)
    sf.write(OUT / "corrected_apt.wav", y, FS, subtype="FLOAT")
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.1), sharex=True)
    offsets = []
    for ax, z, title in zip(
        axes, [x, y], ["Original station audio", "After propagation-delay correction"]
    ):
        times, hz, f, p = tone(z)
        offsets.append(hz)
        if len(offsets) == 1:
            scale = p.max()
        keep = abs(f) < 0.125
        ax.imshow(
            20 * np.log10(p[keep] / scale + 1e-9),
            origin="lower",
            aspect="auto",
            extent=[17.5, 17.5 + 5 * p.shape[1], f[keep][0], f[keep][-1]],
            cmap="viridis",
            vmin=-35,
            vmax=0,
        )
        ax.set(ylabel="Offset (Hz)", title=title + "   /   2400 Hz reference")
        ax.grid(False)
    axes[1].set_xlabel("Recording time (s)   •   shared scale from −35 to 0 dB")
    save(fig, "doppler_correction_result")
    pred = np.interp(times, t, g["audio_Hz"])
    csv(
        "tone",
        "seconds,original_Hz,corrected_Hz,predicted_Hz",
        np.c_[times, *offsets, pred],
    )
    keep = (times >= 150) & (times <= 800)
    measures = [rms(v[keep]) for v in offsets]
    metrics.update(
        before_Hz=measures[0],
        after_Hz=measures[1],
        bias_Hz=offsets[1][keep].mean(),
        spread_Hz=offsets[1][keep].std(),
        model_r=np.corrcoef(offsets[0][keep], pred[keep])[0, 1],
        sensitivity_Hz={
            str(delta): rms(
                (offsets[0] - np.interp(times + delta, t, g["audio_Hz"]))[keep]
            )
            for delta in [-5, 0, 5]
        },
    )
    fig, ax = plt.subplots(figsize=(9, 3.1))
    for v, c, l in zip(
        [*offsets, pred], [orange, teal, blue], ["Original", "Corrected", "Predicted"]
    ):
        ax.plot(times[keep], 1000 * v[keep], color=c, label=l)
    ax.set(xlabel="Recording time (s)", ylabel="Offset from 2400 Hz (mHz)")
    ax.legend(ncol=3, frameon=False)
    save(fig, "residual")
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    for z, name, c in [(x, "before", orange), (y, "after", teal)]:
        print("Testing repeated A and B sync:", name, flush=True)
        raster, m = decode(z)
        ok = m[:, 4] > 0
        csv("sync_" + name, "time_s,score_A,score_B,clock_phase_samples,accepted", m)
        metrics[name] = dict(
            slots=len(m),
            accepted=int(ok.sum()),
            first=int(np.flatnonzero(ok)[0]),
            last=int(np.flatnonzero(ok)[-1]),
            phase_span_words=np.ptp(m[ok, 3]) / 4,
            phase_std_words=m[ok, 3].std() / 4,
        )
        axes[0].scatter(
            m[ok, 0], (m[ok, 3] - np.median(m[ok, 3])) / 4, s=1, color=c, label=name
        )
    axes[0].set_ylabel("Line phase (words)")
    axes[0].legend(markerscale=5)
    axes[1].scatter(m[:, 0], m[:, 1:3].min(1), s=1, color=blue)
    axes[1].axhline(0.65, color=orange, ls="--")
    axes[1].set(xlabel="Recording time (s)", ylabel="Lower sync score")
    save(fig, "synchronization")
    for img, name in zip(
        [raster, *channels(raster)], ["decoded_weather_image", "A", "B"]
    ):
        Image.fromarray(img).save(OUT / (name + ".png"))
    metrics.update(compare(raster, m), noise_rejected=noise_control())
    ref = np.asarray(Image.open(DATA / "station.png").convert("L"))
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.5))
    for row, (label, img, dy) in enumerate(
        [("Python", raster, 0), ("Station", ref, metrics["dy"])]
    ):
        for j, part in enumerate(channels(img)):
            axes[row, j].imshow(
                part[900 + dy : 1400 + dy], cmap="gray", vmin=0, vmax=255
            )
            axes[row, j].set_title(label + "   /   Channel " + "AB"[j])
            axes[row, j].axis("off")
    save(fig, "comparison")
    link = estimate(obs, g)
    csv(
        "link",
        "seconds,km,FSPL_dB,model_dBHz,proxy40_dBHz,proxy32_dBHz,proxy46_dBHz,early_dBHz,late_dBHz",
        link,
    )
    good = np.isfinite(link[:, 4])
    metrics.update(
        link_medians=np.nanmedian(link, axis=0).tolist(),
        valid_bins=int(good.sum()),
        median_gap=np.nanmedian(link[:, 4] - link[:, 3]),
        peak_proxy=np.nanmax(link[:, 4]),
        trend_r=np.corrcoef(link[good, 3], link[good, 4])[0, 1],
    )
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(link[:, 0], link[:, 3], color=blue, label="Conditional RF model")
    ax.plot(link[:, 0], link[:, 4], color=teal, label="Waterfall estimate")
    ax.fill_between(
        link[:, 0],
        link[:, 7],
        link[:, 8],
        color=teal,
        alpha=0.2,
        label="Noise-window sensitivity",
    )
    ax.set(xlabel="Pass time (s)", ylabel="C/N₀ (dB-Hz)")
    ax.legend(frameon=False, ncol=3, fontsize=9)
    save(fig, "budget")
    result = json.dumps(metrics, indent=2, allow_nan=False, default=float)
    (OUT / "metrics.json").write_text(result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline", action="store_true", help="never download absent files"
    )
    main(parser.parse_args().offline)
