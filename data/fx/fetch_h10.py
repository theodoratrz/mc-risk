#!/usr/bin/env python3
"""Rebuild the committed FX snapshot from the Federal Reserve Board's H.10 release.

    python3 data/fx/fetch_h10.py                 # download, write the CSV, print its SHA-256
    python3 data/fx/fetch_h10.py --zip FILE.zip  # use a package downloaded before

Source: Board of Governors of the Federal Reserve System (US), H.10 Foreign
Exchange Rates, daily, from the XML package linked on the release page,
https://www.federalreserve.gov/releases/h10/data/FRB_h10_xml.zip
(release page: https://www.federalreserve.gov/releases/h10/current/).

The repository does not need this script to run: the snapshot it writes is
committed with its SHA-256, and tests check that checksum. It is here to show
where the numbers came from. The Board is retiring its Data Download Program
(preformatted packages on 31 March 2027, the page on 1 July 2027) and says the
XML stays on the release pages; if this URL stops working after March 2027,
the committed snapshot remains the reproducible source.

Values are written exactly as published (four decimals), in the release's own
units: EUR, GBP and AUD in U.S. dollars per unit of the currency, the others in
units of the currency per U.S. dollar. Only dates on which every chosen series
has a value are kept (the release marks holidays and gaps "ND").

Standard library only.
"""

import argparse
import hashlib
import io
import sys
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

URL = "https://www.federalreserve.gov/releases/h10/data/FRB_h10_xml.zip"

# Currency code -> (H.10 series, True if quoted in U.S. dollars per unit).
SERIES = {
    "EUR": ("RXI$US_N.B.EU", True),
    "GBP": ("RXI$US_N.B.UK", True),
    "JPY": ("RXI_N.B.JA", False),
    "CHF": ("RXI_N.B.SZ", False),
    "CAD": ("RXI_N.B.CA", False),
    "AUD": ("RXI$US_N.B.AL", True),
    "SEK": ("RXI_N.B.SD", False),
}

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "h10_daily_2021-12-01_2026-11-30.csv"


def read_package(data: bytes) -> dict:
    """Series name -> {date: value string} for the chosen series."""
    wanted = {name for name, _ in SERIES.values()}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        xml = z.read("H10_data.xml")
    # The series name is an attribute of the parent, so watch start tags too.
    out, current = {}, None
    for event, elem in ET.iterparse(io.BytesIO(xml), events=("start", "end")):
        tag = elem.tag.rsplit("}", 1)[-1]
        if event == "start" and tag == "Series":
            name = elem.get("SERIES_NAME")
            current = name if name in wanted else None
            if current:
                out[current] = {}
        elif event == "end" and tag == "Obs":
            if current and elem.get("OBS_STATUS") == "A":
                out[current][elem.get("TIME_PERIOD")] = elem.get("OBS_VALUE")
            elem.clear()
        elif event == "end" and tag == "Series":
            current = None
            elem.clear()
    missing = wanted - out.keys()
    if missing:
        sys.exit(f"series not in the package: {sorted(missing)}")
    return out


def write_csv(series: dict, first: str, last: str) -> str:
    codes = list(SERIES)
    names = [SERIES[c][0] for c in codes]
    dates = sorted(set.intersection(*(set(series[n]) for n in names)))
    dates = [d for d in dates if first <= d <= last]
    lines = [
        "# Source: Board of Governors of the Federal Reserve System (US), H.10 Foreign",
        "# Exchange Rates, daily (https://www.federalreserve.gov/releases/h10/). Public",
        "# domain; the Board asks to be cited as the source and gives no warranty of",
        "# accuracy. Values as published. Units: EUR, GBP, AUD in USD per unit of the",
        "# currency; JPY, CHF, CAD, SEK in units of the currency per USD.",
        "# Series: " + ", ".join(f"{c}={SERIES[c][0]}" for c in codes),
        "# Rows: dates on which every series has a value.",
        "date," + ",".join(codes),
    ]
    for d in dates:
        lines.append(d + "," + ",".join(series[n][d] for n in names))
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zip", type=Path, help="a downloaded FRB_h10_xml.zip instead of fetching")
    ap.add_argument("--from", dest="first", default="2021-12-01")
    ap.add_argument("--to", dest="last", default="2026-11-30")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    if args.zip:
        data = args.zip.read_bytes()
    else:
        req = urllib.request.Request(URL, headers={"User-Agent": "mc-risk fetch_h10.py"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
    text = write_csv(read_package(data), args.first, args.last)
    args.out.write_text(text)
    digest = hashlib.sha256(text.encode()).hexdigest()
    print(f"{digest}  {args.out.name}")
    print(f"{text.count(chr(10)) - 8} rows")


if __name__ == "__main__":
    main()
