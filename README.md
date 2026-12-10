# nwp-europe-maps

Scripts that pull open NWP forecast fields over HTTP byte-range requests and render synoptic and regional weather maps for Europe, the Euro-Atlantic sector, Greece and the northern hemisphere polar cap.

<table>
  <tr>
    <td width="50%"><img src="docs/samples/polar_vortex_10hpa.png" alt="10 hPa polar vortex"></td>
    <td width="50%"><img src="docs/samples/wet_bulb_zero_greece.png" alt="Wet-bulb zero level over Greece"></td>
  </tr>
  <tr>
    <td><sub><b>10 hPa polar vortex</b> (<code>polar_vortex_10hpa</code>): temperature, geopotential and wind. ECMWF AIFS Single, run 2026-12-09 18Z, +24 h.</sub></td>
    <td><sub><b>Wet-bulb zero level</b> (<code>wet_bulb_zero</code>) over Greece. UKMO Global 10 km, run 2026-12-02 00Z, +24 h.</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/samples/rh850_europe.png" alt="850 hPa relative humidity and streamlines"></td>
    <td width="50%"><img src="docs/samples/aifs_ens_precip24h_prob.png" alt="24 h precipitation probability from AIFS-ENS"></td>
  </tr>
  <tr>
    <td><sub><b>850 hPa relative humidity</b> (<code>rh850</code>) with streamlines; grey is below model terrain. UKMO Global 10 km, run 2026-12-02 00Z, +24 h.</sub></td>
    <td><sub><b>Probability of 24 h precipitation &ge; 10 mm</b> (<code>precip24h_prob</code>), 51 members. ECMWF AIFS-ENS, run 2026-12-09 18Z, +24-48 h.</sub></td>
  </tr>
</table>

## About

Developed for the model-maps section of [Meteokav.gr](https://meteokav.gr), a weather website for Kavala and Northern Greece.

## Models

- **NOAA AIGFS / HGEFS** (`generate_noaa_europe_gallery.py`): 0.25 deg GRIB2 fields from NOAA NOMADS. AIGFS deterministic (0-384 h) and HGEFS 62-member ensemble mean/spread (0-240 h), rendered over `europe_zoom`, `euro_atlantic` and `greece_zoom`.
- **ECMWF AIFS Single v2 / AIFS-ENS v2** (`generate_ecmwf_europe_gallery.py`): 0.25 deg GRIB2 fields from ECMWF Open Data. Deterministic (0-360 h) and 51-member ensemble probabilities, mean, spread and anomalies (0-360 h), plus the northern hemisphere 10 hPa polar vortex (`arctic_polar`).
- **UKMO Global 10 km** (`generate_ukmo_hd_gallery.py`): 00Z and 12Z deterministic HDF5/NetCDF4 fields from the Met Office AWS S3 bucket (`0.09375 x 0.140625` deg). 56 parameters over `europe_zoom`, `euro_atlantic` (0-144 h), `greece_zoom` and `north_greece_zoom` (0-120 h).

All map slugs, units and definitions are listed in [PARAMETERS.md](PARAMETERS.md).

## Technical highlights

- **Range-sliced HDF5 (UKMO).** The Met Office NetCDF4/HDF5 files are read over HTTP byte ranges. Only the `128 x 128` chunks that cover the Europe and Greece subgrids are fetched, not the global fields.
- **Ensemble streaming (AIFS-ENS).** The ECMWF `.index` files locate individual GRIB messages, so `tp` and `sf` are streamed by byte range from all 51 members (`-cf` / `-pf`). Exceedance probabilities, means and spreads are computed without downloading whole GRIB files.
- **Terrain masking.** Pressure-level fields that fall below the model orography are masked and drawn grey. Before reprojection, those below-ground cells are filled from the nearest valid cell on the native grid, so interpolation and streamlines do not pick up extrapolated values.
- **Wet-bulb and freezing levels.** Wet-bulb temperature comes from the isobaric psychrometric balance, solved with damped Newton-Raphson. Freezing-level and wet-bulb-zero heights are found top-down, with constant mixing ratio assumed below terrain. Equivalent potential temperature follows Bolton (1980).
- **ERA5 anomalies.** The 1990-2019 6-hourly climatology is fitted with `K = 5` annual harmonics per synoptic hour using streaming normal equations, with cross-validation, and stored as one compact offline file used by the anomaly maps.
- **Output handling.** PNG-8 (palette-quantised) by default. Images and caches are written atomically (temporary file plus `os.replace`). Per-run JSON manifests are updated under file locks, with a guard that stops `latest` from moving back to an older run.

## Setup

Requires Python 3.10 or newer.

NOAA and ECMWF pipelines (needs `pygrib` / ecCodes):

```bash
pip install -r requirements.txt
```

UKMO pipeline (needs `h5py`):

```bash
pip install -r requirements_ukmo.txt
```

For the ECMWF AIFS anomaly maps (`Z500`, `T850`, `T2m`), build the local ERA5 1990-2019 climatology once:

```bash
python3 build_era5_1990_2019_clim.py
```

This writes `assets/era5_clim_1990_2019_nh.npz`. To add header logos, place `assets/logo.png` and `assets/sqlogo.png`; without them the header adjusts automatically.

## Usage

```bash
python3 generate_noaa_europe_gallery.py --auto-latest --model both --view all
python3 generate_ecmwf_europe_gallery.py --auto-latest --model both --view all
python3 generate_ukmo_hd_gallery.py --auto-latest --view all
```

Use `--only-fhrs`, `--only-slugs`, `--view` or `--format` (`png8`, `png`, `webp`, `webp_lossless`) for smaller test runs.

## License

Copyright (C) 2026 filipposkasa. The code is released under the [GNU Affero General Public License v3.0](LICENSE).

The license covers the code only. Data and the sample maps keep the terms of their providers:

- **NOAA/NCEP AIGFS and HGEFS:** U.S. Public Domain.
- **ECMWF Open Data (AIFS Single v2, AIFS-ENS v2):** CC BY 4.0, &copy; ECMWF.
- **UK Met Office Global 10 km:** British Crown copyright, CC BY-SA 4.0. The UKMO sample maps are derived from this data and carry the same license.
- **ERA5 climatology:** ERA5 reanalysis (Hersbach et al., 2020), Copernicus Climate Change Service (C3S), accessed through WeatherBench2. Free to use with attribution under the Copernicus license. The repository only contains the script that builds the climatology, not the data.
- **Vector layers (`assets/*.geojson`):** derived from Natural Earth (public domain).
