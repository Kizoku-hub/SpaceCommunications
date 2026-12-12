# PH035IU • Project 7 | A NOAA-19 pass from audio to weather imagery

Can a range prediction stabilize the 2400 Hz APT clock? Does the decoded scene agree with the station product? This release studies [SatNOGS 11510920](https://network.satnogs.org/api/observations/11510920/?format=json), recorded by ik1jns at station 446, Italy, on 30 April 2025. The NOAA-19 signal is genuine. Its saved artifact is **mono audio after FM detection**. It preserves a measurable time-scale Doppler effect. The ±3 kHz orbit curve is a prediction only.

![Decoded channels and the station comparison](results/comparison.png)

## Run from the unzipped Project7 folder

Use Python 3.12 (tested on Linux) and a virtual environment. No FFmpeg or SDR hardware is needed for the archived pass. Allow roughly 2 GB of free RAM and 300 MB of working space in addition to Python and its packages.

    python -m venv .venv

Activate on macOS/Linux with `source .venv/bin/activate` or Windows PowerShell with `.venv\Scripts\Activate.ps1`. Use python3 or py -3.12 for the first command if needed.

    python -m pip install -r requirements.txt
    python main.py --offline
    python tests.py

After installation the included five inputs suffice for the offline run. To restore absent inputs automatically, use **python main.py**. That command uses cached files first. It creates results/ as needed and replaces outputs with the same names. The archive includes reference results except the large generated audio. Run from this directory. Do not commit .venv.

## What to inspect

1. **fetch_metop.py** preserves the earlier filename. Run it by itself to check/restore the input cache. It reads sources.json, checks SHA-256, the satellite ID, mode, carrier and TLE checksums. It checks live fields on a metadata re-download and restores the pinned snapshot so changing station status cannot change this study. No current TLE or unrelated pass is substituted.
2. **process_metop.py** uses observation.json (UTC, TLE, station_lat, station_lng, station_alt) and pass.ogg. SGP4 states are rotated into Earth-fixed coordinates, including the rotation term. The program uses u = t − [ρ(t) − ρ(0)]/c and samples the audio on a uniform emission-time grid. This corrects timing and pitch together. The 137.1 MHz prediction is never mixed into audio.
3. **demodulate_apt.py** filters the audio, extracts the amplitude envelope, and checks normalized correlation with both sync markers. Each slot uses the clock inferred from repeated peaks. Both scores must reach 0.65. Black rows are rejected, not observations of dark ground. Each 2080-word line yields A[86:995] and B[1126:2035] in Python zero-based slicing.
4. **validate.py** compares recovered imagery with station.png only after decoding. Alignment uses earlier B rows. Later accepted rows test both channels. A noise-only input must fail.
5. **calculate_cno.py** estimates RF C/N₀ from waterfall.png and compares it with a scenario using 5 W, assumed 0 dBi transmitter gain, G/T = −27 dB/K and 3 dB losses. The PNG color scale, fixed pixel geometry and baseline assumptions make this a proxy. Do not use the estimator on arbitrary PNGs. station.json documents the turnstile but provides no measured G/T.
6. **main.py** orchestrates steps 1–5 and plots results. **tests.py** runs four checks covering geometry, noise rejection, image extraction and distance scaling.

## Reproduce every figure with python main.py

| Report or product | File in results/ | What it establishes |
|---|---|---|
| Fig. 1 | geometry.png, orbit.csv | 958 one-second samples including both scheduled endpoints, elevation around 75° |
| Fig. 2 | doppler_correction_result.png | Original and corrected audio spectrograms around 2400 Hz |
| Fig. 3 | residual.png, tone.csv | Offsets in Hz in CSV, mHz on plot, RMS about 0.04165 to 0.00400 Hz |
| Fig. 4 | synchronization.png, sync_before.csv, sync_after.csv | Phase spread and A/B lock, 1440 of 1906 slots accepted after correction |
| Fig. 5 | decoded_weather_image.png, A.png, B.png | Full raster and two 909-column products in reception order |
| Fig. 6 | comparison.png | Same scene from the station decoder and Python, with one-row registration |
| Fig. 7 | budget.png, link.csv | Ten-second model and waterfall estimates. NaN means nonpositive excess. |
| Other | metrics.json, corrected_apt.wav | Numerical checks and float mono 16640 Hz corrected audio |

Small differences across DSP libraries are possible. The reference is a second decode of the same observation, not a separate overpass. The 150–800 s measurement interval avoids fades. The time origin is assumed to equal scheduled start. See the report for sensitivity and limits.

## Troubleshooting

- For a missing archive asset, check Internet access and run without --offline. Archive access can be intermittent. Retain the supplied cache. A changed checksum is an error. Move the affected file aside and restore from the ZIP or verified source.
- If SoundFile cannot load, install the system libsndfile library. Use a fresh 64-bit Python 3.12 environment for pinned wheels.
- A "No coherent APT line clock" exception means the decoder found no consistent markers. Check signal type before adjusting thresholds. Treat old output files as stale after an interrupted run.
- The decoder expects this particular pass and a stable line phase. Other passes require independent metadata, registration, time windows and waterfall calibration. Editing the ID alone is insufficient.

## Provenance, credits and reuse

Adapted from the group's [bb4bd71 baseline](https://github.com/grezil/satellite-ZYIO-9572-5451-0893-4246-Doppler-SGP4-/tree/bb4bd71e62fda759cc6b8f4524a4d492a99b90a4) with ChatGPT assistance. No Metop-C artifact is used as NOAA data. [NOAA KLM Guide §4.2](https://www.star.nesdis.noaa.gov/mirs/documents/0.0_NOAA_KLM_Users_Guide.pdf) defines APT. See [course lectures](https://github.com/Kizoku-hub/SpaceCommunications/tree/main/Lectures) and [Vallado et al.](https://celestrak.org/publications/AIAA/2006-6753/).

Observation data © SatNOGS contributors, ik1jns / IK1JNS-VHF, station 446, Libre Space Foundation, [observation 11510920](https://network.satnogs.org/observations/11510920/). [SatNOGS data terms](https://network.satnogs.org/about/) • [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The included observation data and adaptations (resampled audio, images, graphs and derived data) carry this attribution and license. Changes include JSON formatting, extraction, timing correction, masking, contrast scaling, cropping and plotting. Exact URLs and hashes are in sources.json. No endorsement implied.
