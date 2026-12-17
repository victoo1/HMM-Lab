# Application data

## ann_arbor_precip.csv

Daily precipitation, 2015-01-01 to 2024-12-31 (3,653 days, none missing), NOAA NCEI GHCN-Daily
station USC00200230, "ANN ARBOR U OF MICH, MI US".

- Source file: https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/access/USC00200230.csv
- Retrieved: 2026-12-16 (SHA-256 of the raw file is in `ann_arbor_precip.provenance.json`).
- Terms: GHCN-Daily is a U.S. Government work; NOAA/NCEI data are provided without restriction on
  use or redistribution. Please cite: Menne, M.J., I. Durre, B. Korzeniewski, S. McNeill, K. Thomas,
  X. Yin, S. Anthony, R. Ray, R.S. Vose, B.E. Gleason, and T.G. Houston (2012): Global Historical
  Climatology Network - Daily (GHCN-Daily), Version 3. NOAA National Climatic Data Center.
  doi:10.7289/V5D21VHZ.
- Columns: `date`, `prcp_mm` (source PRCP in tenths of mm divided by 10), and the PRCP measurement,
  quality and source flags (`mflag`, `qflag`, `sflag`). In this window no day has a quality flag;
  507 days have measurement flag `T` (trace), recorded as 0 mm.

Preprocessing (`scripts/fetch_weather.py`, then `hmmlab/application.py`): sort by date; require
no duplicate dates, no missing days and no missing or negative precipitation; encode
wet = precipitation > threshold (default 0 mm, so trace days are dry).

Rebuild: `python scripts/fetch_weather.py` (downloads) or `--raw FILE` for a saved download. The
station file is updated by NOAA, so later downloads have a different checksum; values for past
dates can also be revised.

## ann_arbor_precip.default_fit.json

The default two-state EM fit shown when Lab 5 opens (K = 2, 3 starts, seed 0, max_iter 1000,
tol 1e-4, full range, threshold 0 mm). Regenerate with
`python -c "from hmmlab.application import default_fit; default_fit(refresh=True)"`.
`tests/test_api.py` checks that it equals a fresh fit.

## local/

Gitignored. `scripts/fetch_market.py` saves FRED index downloads here for local exploration only. These files are not reproducible from the repository (FRED serves a recent window that moves with the retrieval date) and are not used by tests, CI or the app; limitations are listed in the script's docstring.
