"""Fetch the two sample clips used by the demo configs.

Source: Intel IoT DevKit sample videos, licensed CC BY 4.0
https://github.com/intel-iot-devkit/sample-videos
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/"
FILES = ["person-bicycle-car-detection.mp4", "car-detection.mp4"]
OUT = Path(__file__).resolve().parent.parent / "samples"


def main() -> int:
    OUT.mkdir(exist_ok=True)
    for name in FILES:
        dest = OUT / name
        if dest.exists():
            print(f"exists  {dest}")
            continue
        urllib.request.urlretrieve(BASE + name, dest)
        print(f"saved   {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
