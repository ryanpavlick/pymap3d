"""
Compare the table of leap seconds with the official list of the IERS

    python scripts/check_leap_seconds.py

This fails if a leap second is missing from _LEAP_SECONDS in src/pymap3d/earth_orientation.py. They are
announced about six months ahead. GitHub runs this each month: .github/workflows/leap_seconds.yml
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import sys
from urllib.request import Request, urlopen

from pymap3d.earth_orientation import _LEAP_SECONDS

# the list of the IERS, and a copy of it
SOURCES = (
    "https://hpiers.obspm.fr/iers/bul/bulc/ntp/leap-seconds.list",
    "https://data.iana.org/time-zones/data/leap-seconds.list",
)
NTP_EPOCH = datetime(1900, 1, 1, tzinfo=timezone.utc)


def read_list(text: str) -> tuple:
    """leap seconds as (UTC time, TAI - UTC), and when the list expires"""

    expires, leaps = None, []
    for line in text.splitlines():
        if line.startswith("#@"):
            expires = NTP_EPOCH + timedelta(seconds=int(line[2:].split()[0]))
        elif line.strip() and not line.startswith("#"):
            seconds, total = line.split("#")[0].split()
            leaps.append((NTP_EPOCH + timedelta(seconds=int(seconds)), int(total)))
    if expires is None or len(leaps) < 28:
        raise ValueError("this is not a list of leap seconds")

    return leaps, expires


def download() -> str:
    for url in SOURCES:
        try:
            with urlopen(Request(url, headers={"User-Agent": "Python"}), timeout=60) as f:
                text = f.read().decode()
            read_list(text)
        except (OSError, ValueError) as error:
            print(f"{url}: {error}")
        else:
            print(f"read {url}")
            return text
    sys.exit("no list of leap seconds could be read")


if __name__ == "__main__":
    official, expires = read_list(download())
    ours = [(t, total) for t, total in _LEAP_SECONDS if t >= official[0][0]]
    if ours != official:
        for t, total in sorted(set(official) ^ set(ours)):
            where = "the official list" if (t, total) in official else "PyMap3D"
            print(f"only in {where}: TAI - UTC is {total} seconds from {t:%Y-%m-%d} on")
        sys.exit("update _LEAP_SECONDS in src/pymap3d/earth_orientation.py")
    if expires < datetime.now(timezone.utc):
        sys.exit(f"the official list expired on {expires:%Y-%m-%d}")
    print(f"the table is complete until {expires:%Y-%m-%d}")
