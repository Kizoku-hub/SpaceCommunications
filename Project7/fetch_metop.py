"""Replaces the old Metop fallback. This project targets a single archived NOAA pass."""

import hashlib, json
from pathlib import Path
import requests
from sgp4.io import verify_checksum

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "results"


def acquire(offline=False):
    DATA.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    manifest = json.loads((ROOT / "sources.json").read_text())
    for name, info in manifest.items():
        dest = DATA / name
        if not dest.exists():
            if offline:
                raise FileNotFoundError(
                    f"{name} missing. Run without --offline to restore."
                )
            r = requests.get(info["url"], timeout=(15, 180))
            r.raise_for_status()
            raw = r.content
            if name.endswith(".json"):
                live = r.json()
                # Preserve reproducibility even if the station profile changes.
                snapshot = info["snapshot"]
                if name == "observation.json":
                    for field in [
                        "id",
                        "norad_cat_id",
                        "start",
                        "end",
                        "station_lat",
                        "station_lng",
                        "station_alt",
                        "observation_frequency",
                        "tle1",
                        "tle2",
                        "transmitter_mode",
                    ]:
                        if live.get(field) != snapshot[field]:
                            raise ValueError("Archive metadata changed: " + field)
                elif live.get("id") != snapshot["id"]:
                    raise ValueError("Unexpected station")
                raw = json.dumps(snapshot, indent=2).encode()
            if hashlib.sha256(raw).hexdigest() != info["sha256"]:
                raise ValueError(
                    f"Unexpected download for {name}. Check archive before use."
                )
            dest.write_bytes(raw)
        if hashlib.sha256(dest.read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError(f"Checksum mismatch: {name}. Move it aside and re-run.")
    obs = json.loads((DATA / "observation.json").read_text())
    if (
        obs["id"],
        obs["norad_cat_id"],
        obs["transmitter_mode"],
        obs["observation_frequency"],
    ) != (11510920, 33591, "APT", 137100000):
        raise ValueError("Expected NOAA-19 APT observation 11510920")
    verify_checksum(obs["tle1"], obs["tle2"])
    return obs


if __name__ == "__main__":
    print(acquire()["start"])
