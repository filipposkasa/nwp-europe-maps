# nwp-europe-maps

Scripts to download open NWP forecast fields via HTTP byte-range requests and render synoptic and regional weather maps over Europe, the Euro-Atlantic, Greece, and the northern hemisphere polar stereographic disc.

## Models

- **NOAA AIGFS / HGEFS** (`generate_noaa_europe_gallery.py`): 0.25 deg GRIB2 fields from NOAA NOMADS — AIGFS deterministic (0-384 h) and HGEFS 62-member ensemble mean/spread (0-240 h), rendered over `europe_zoom`, `euro_atlantic`, and `greece_zoom`.
- **ECMWF AIFS Single v2 / AIFS-ENS v2** (`generate_ecmwf_europe_gallery.py`): 0.25 deg GRIB2 fields from ECMWF Open Data — deterministic (0-360 h), 51-member ensemble probabilities/mean/spread/anomalies (0-360 h), plus northern hemisphere 10 hPa polar vortex (`arctic_polar`).
- **UKMO Global 10 km** (`generate_ukmo_hd_gallery.py`): 00Z and 12Z deterministic HDF5/NetCDF4 fields from the Met Office AWS S3 bucket (`0.09375 x 0.140625` deg) — 56 parameters over `europe_zoom`, `euro_atlantic` (0-144 h), `greece_zoom`, and `north_greece_zoom` (0-120 h).

## Setup

NOAA and ECMWF pipelines (requires `pygrib` / ecCodes):

```bash
pip install -r requirements.txt
```

UKMO pipeline (requires `h5py`):

```bash
pip install -r requirements_ukmo.txt
```

For ECMWF AIFS anomaly maps (`Z500`, `T850`, `T2m`), build the local ERA5 1990-2019 6-hourly harmonic climatology (K = 5 annual harmonics from WeatherBench2) once:

```bash
python3 build_era5_1990_2019_clim.py
```

This writes `assets/era5_clim_1990_2019_nh.npz`. If you want custom header logos, place `assets/logo.png` and `assets/sqlogo.png`; otherwise the header adjusts automatically.

## Usage

```bash
python3 generate_noaa_europe_gallery.py --auto-latest --model both --view all
python3 generate_ecmwf_europe_gallery.py --auto-latest --model both --view all
python3 generate_ukmo_hd_gallery.py --auto-latest --view all
```

Use `--only-fhrs`, `--only-slugs`, `--view`, or `--format` (`png8`, `png`, `webp`, `webp_lossless`) for smaller test runs. See [PARAMETERS.md](PARAMETERS.md) for the full list of map slugs, units, and definitions.

## Data licenses

- NOAA/NCEP AIGFS & HGEFS: U.S. Public Domain.
- ECMWF Open Data (AIFS Single v2, AIFS-ENS v2): CC BY 4.0 (© ECMWF).
- UK Met Office Global 10 km: British Crown copyright, CC BY-SA 4.0.
- Vector boundaries (`assets/*.geojson`): Natural Earth (Public Domain) and Greek prefecture boundaries.
