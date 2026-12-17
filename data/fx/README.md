# FX snapshot: Federal Reserve H.10 daily exchange rates

`h10_daily_2021-12-01_2026-11-30.csv` holds daily exchange rates for seven
currencies against the U.S. dollar, 1 December 2021 to 30 November 2026: 1,249
dates on which all seven have a value. It is the input of the real-data
example: an **FX book** (a U.S. investor holding foreign currencies), not
equities.

| Column | Currency | H.10 series | Units as published |
|---|---|---|---|
| EUR | euro | `RXI$US_N.B.EU` | USD per euro |
| GBP | pound sterling | `RXI$US_N.B.UK` | USD per pound |
| JPY | yen | `RXI_N.B.JA` | yen per USD |
| CHF | Swiss franc | `RXI_N.B.SZ` | francs per USD |
| CAD | Canadian dollar | `RXI_N.B.CA` | Canadian dollars per USD |
| AUD | Australian dollar | `RXI$US_N.B.AL` | USD per Australian dollar |
| SEK | Swedish krona | `RXI_N.B.SD` | kronor per USD |

Values are exactly as published (four decimals). The example inverts the
per-USD columns so that every asset is priced in USD per unit
(`mcr_calibrate --per-usd JPY,CHF,CAD,SEK`).

## Source and citation

Board of Governors of the Federal Reserve System (US), *H.10 Foreign Exchange
Rates*, daily, https://www.federalreserve.gov/releases/h10/. Taken from the
release's XML package,
https://www.federalreserve.gov/releases/h10/data/FRB_h10_xml.zip (package of
14 December 2026), fetched on 17 December 2026.

**Terms.** The Board's website disclaimer
(https://www.federalreserve.gov/disclaimer.htm, Copyright/trademark section)
states that, unless otherwise indicated, information on the Board's website is
in the public domain and may be copied and distributed without permission,
and asks that the Board be cited as the source. The H.10 release and
historical data pages carry no third-party copyright notice (checked on
17 December 2026). The Board's disclaimer also states that it gives no
warranty about the information on its website; that applies to these numbers
too. The data was taken from the Board directly, not from FRED, whose terms
do not allow redistribution. No Board seal or logo is used.

## Checksum

```
d80b6983195f0b6a3c8225ed8a1d1ffe653252c25bef52f61f94ff99221424a7  h10_daily_2021-12-01_2026-11-30.csv
```

The test suite checks it (`FxSnapshot.Sha256`), so the example always runs on
these exact bytes, with no network access.

## Rebuilding it

```sh
python3 data/fx/fetch_h10.py                  # download the package, rewrite the CSV, print the SHA-256
python3 data/fx/fetch_h10.py --zip FRB_h10_xml.zip   # or from a package saved earlier
```

Standard library only. Run on 17 December 2026, both a live download and the
saved 14 December package gave the checksum above. The Board is retiring its
Data Download Program: preformatted packages end on 31 March 2027 and the
program's page is removed on 1 July 2027, while the Board says XML stays on
the statistical release pages. The script reads the release page's XML
package, but **it may stop working after March 2027** if that link moves. The
committed snapshot and its checksum are the reproducible source; the script
documents where the numbers came from.
