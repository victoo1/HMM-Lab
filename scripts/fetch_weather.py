"""Build the bundled Lab 5 dataset from NOAA GHCN-Daily (public domain).

    python scripts/fetch_weather.py                # download and rebuild
    python scripts/fetch_weather.py --raw FILE     # rebuild from a previously downloaded file

Source: NOAA National Centers for Environmental Information, Global Historical
Climatology Network - Daily (GHCN-Daily), station USC00200230 "ANN ARBOR U OF MICH".
GHCN-Daily is a U.S. Government work distributed without restriction; NOAA asks that
the dataset be cited (Menne et al. 2012, see data/applications/README.md).

Output: data/applications/ann_arbor_precip.csv with columns
    date, prcp_mm, mflag, qflag, sflag
and data/applications/ann_arbor_precip.provenance.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd

STATION = "USC00200230"
URL = f"https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/access/{STATION}.csv"
START, END = "2015-01-01", "2024-12-31"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "applications" / "ann_arbor_precip.csv"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, help="previously downloaded station CSV")
    args = ap.parse_args(argv)

    raw = args.raw
    if raw is None:
        raw = ROOT / "data" / "applications" / f".{STATION}.raw.csv"
        print(f"downloading {URL}", flush=True)
        urllib.request.urlretrieve(URL, raw)
    sha = hashlib.sha256(raw.read_bytes()).hexdigest()

    d = pd.read_csv(raw, usecols=["STATION", "DATE", "NAME", "PRCP", "PRCP_ATTRIBUTES"], low_memory=False,
                    dtype={"PRCP_ATTRIBUTES": str})
    d["DATE"] = pd.to_datetime(d["DATE"])
    d = d.sort_values("DATE")
    d = d[(d["DATE"] >= START) & (d["DATE"] <= END)]
    if d["DATE"].duplicated().any():
        raise SystemExit("duplicate dates in source")
    expected = pd.date_range(START, END, freq="D")
    if len(d) != len(expected) or not (d["DATE"].values == expected.values).all():
        raise SystemExit("source is missing days in the requested window")
    if d["PRCP"].isna().any():
        raise SystemExit(f"{int(d['PRCP'].isna().sum())} days lack PRCP in the window")
    if (d["PRCP"] < 0).any():
        raise SystemExit("negative precipitation in source")

    attrs = d["PRCP_ATTRIBUTES"].fillna(",,").str.split(",", expand=True)
    out = pd.DataFrame({
        "date": d["DATE"].dt.strftime("%Y-%m-%d"),
        "prcp_mm": d["PRCP"].astype(float) / 10.0,  # GHCN-Daily PRCP is in tenths of mm
        "mflag": attrs[0].fillna(""),
        "qflag": attrs[1].fillna(""),
        "sflag": attrs[2].fillna(""),
    })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    prov = {
        "source": "NOAA NCEI Global Historical Climatology Network - Daily (GHCN-Daily), version 3",
        "station": STATION,
        "station_name": str(d["NAME"].iloc[0]),
        "url": URL,
        "retrieved": date.today().isoformat(),
        "raw_sha256": sha,
        "date_range": [START, END],
        "n_days": int(len(out)),
        "units": "prcp_mm: millimetres (source tenths of mm divided by 10)",
        "flags": "mflag/qflag/sflag copied from PRCP_ATTRIBUTES; mflag 'T' = trace (recorded as 0)",
        "n_trace_days": int((out["mflag"] == "T").sum()),
        "n_qflag_nonblank": int((out["qflag"] != "").sum()),
        "license": "U.S. Government work; NOAA/NCEI data are provided without restriction on use or redistribution",
        "citation": ("Menne, M.J., I. Durre, B. Korzeniewski, S. McNeill, K. Thomas, X. Yin, S. Anthony, R. Ray, "
                     "R.S. Vose, B.E. Gleason, and T.G. Houston (2012): Global Historical Climatology Network - "
                     "Daily (GHCN-Daily), Version 3. NOAA National Climatic Data Center. doi:10.7289/V5D21VHZ"),
    }
    OUT.with_suffix(".provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(f"wrote {len(out)} days to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
