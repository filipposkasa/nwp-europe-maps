# Parameters

Reference for all 85 map slugs produced by the NOAA, ECMWF, and UKMO scripts.

Model shorthand used in the tables below:
- `aigfs`: NOAA AIGFS 0.25° deterministic (0-384 h, 6 h step)
- `hgefs`: NOAA HGEFS 0.25° 62-member ensemble (0-240 h, 6 h step)
- `aifs`: ECMWF AIFS Single v2 0.25° deterministic (0-360 h, 6 h step)
- `aifs-ens`: ECMWF AIFS-ENS v2 0.25° 51-member ensemble (0-360 h; 6 h step, 12 h for exceedance probabilities)
- `ukmo`: UK Met Office Global ~10 km deterministic, 00Z/12Z only (0-144 h for `europe_zoom` and `euro_atlantic`; 0-120 h for `greece_zoom` and `north_greece_zoom`)

Notes:
- Screen-level fields (`t2m`, `tw2m`, `td2m`, `rh2m`, `fog`, `visibility`) sit at **2 m AGL** in NOAA/ECMWF and **1.5 m AGL** in UKMO.
- In `ukmo`, pressure-level maps mask areas where the model orography lies above the pressure surface in grey.

## Synoptic geopotential, pressure and thickness

| Slug | Models | Units | Description |
| :--- | :--- | :--- | :--- |
| `z500_mslp` | `aigfs`, `aifs`, `ukmo` | `dam`, `hPa` | 500 hPa geopotential height (shaded) with mean sea level pressure isobars and H/L centers. |
| `z850_mslp` | `ukmo` | `dam`, `hPa` | 850 hPa geopotential height with MSLP isobars. |
| `z925` | `ukmo` | `dam` | 925 hPa geopotential height (~750 m ASL) for low-level synoptic pressure patterns. |
| `thick_850_1000` | `ukmo` | `m` (gpm) | 850-1000 hPa geopotential thickness (`Z850 - Z1000`), proportional to layer-mean virtual temperature (1300 m is a common sea-level rain/snow reference). |
| `thick_925_1000` | `ukmo` | `m` (gpm) | 925-1000 hPa geopotential thickness (`Z925 - Z1000`), sensitive to shallow boundary-layer cold air. |
| `mslp_tend3h` | `ukmo` | `hPa/3h` | 3-hour MSLP change (isallobars); negative indicates deepening / pressure falls, positive indicates rises / ridging. |

## Temperature, moisture and freezing altitudes

| Slug | Models | Units | Description |
| :--- | :--- | :--- | :--- |
| `t500` | `aigfs`, `aifs` | `°C` | 500 hPa air temperature with Z500 contours and a dashed `-30 °C` upper cold-pool isotherm. |
| `t850` | `aigfs`, `aifs`, `ukmo` | `°C` | 850 hPa air temperature (~1.5 km ASL) with bold `0 °C` isotherm. |
| `t925` | `ukmo` | `°C` | 925 hPa air temperature (~750 m ASL). |
| `t2m` | `aigfs`, `aifs`, `ukmo` | `°C` | Screen-level air temperature (`2 m` NOAA/ECMWF, `1.5 m` UKMO) with `0 °C` frost contour. |
| `tw2m` | `ukmo` | `°C` | Screen-level (`1.5 m`) isobaric wet-bulb temperature, solved from `Lv(Tw)*(ws(Tw) - w) = (cpd + cpv*w)*(T - Tw)`; accounts for evaporative cooling in precipitation. |
| `td2m` | `ukmo` | `°C` | Screen-level (`1.5 m`) dewpoint temperature (Magnus formula, Alduchov & Eskridge 1996 coefficients). |
| `rh2m` | `ukmo` | `%` | Screen-level (`1.5 m`) relative humidity with `70%` and `90%` contours. |
| `theta_e850` | `ukmo` | `°C` | 850 hPa equivalent potential temperature (Bolton 1980, Eqs. 24 and 39), combining sensible and latent heat to trace air masses and fronts. |
| `freezing_level` | `ukmo` | `m ASL` | Top-down `0 °C` isotherm altitude across 400-1000 hPa (uses the `1.5 m` screen node where 1000 hPa is above ground, and a virtual sea-level node where subsurface). |
| `wet_bulb_zero` | `ukmo` | `m ASL` | Altitude where `Tw = 0 °C` using constant mixing ratio below terrain, bounded by `0 <= WBZ <= freezing_level`; a tighter indicator of snow level in dry air. |

## Stratosphere

| Slug | Models | Units | Description |
| :--- | :--- | :--- | :--- |
| `polar_vortex_10hpa` | `aifs` | `°C`, `dam`, `km/h` | Northern Hemisphere (`20°N-90°N`, `arctic_polar` view) 10 hPa temperature, Z10 contours (32 dam), wind vectors (`>= 30 / 90 / 160 km/h`), plus WMO SSW diagnostics: zonal-mean zonal wind at `60°N` (`ū(60°N)` in m/s) and polar-cap (`60-90°N`) mean temperature. |

## Climate anomalies (vs. ERA5 1990-2019)

Computed against the 6-hourly ERA5 1990-2019 climatology built by `build_era5_1990_2019_clim.py` (`K = 5` annual harmonics from WeatherBench2).

| Slug | Models | Units | Description |
| :--- | :--- | :--- | :--- |
| `z500_anom` | `aifs` | `dam` | 500 hPa geopotential height anomaly with total Z500 contours. |
| `t850_anom` | `aifs` | `°C` | 850 hPa temperature anomaly with T850 contours. |
| `t2m_anom` | `aifs` | `°C` | 2 m air temperature anomaly with T2m contours. |

## Precipitation and snow

Snowfall fields are reported as Snowfall Water Equivalent (`SWE`), where `1 mm SWE = 1 kg/m²` of liquid water (roughly 1 cm of snow at a 10:1 density ratio, though actual depth varies with temperature).

| Slug | Models | Units | Description |
| :--- | :--- | :--- | :--- |
| `precip6h_mslp` | `aigfs`, `aifs` | `mm/6h` | 6-hour accumulated total precipitation with MSLP isobars. |
| `precip_mslp` | `ukmo` | `mm` | Short-period precipitation matching the view cadence: `1 h` (`1-48 h`), `3 h` (`51-96 h`), `6 h` (`102-120 h`) for `greece_zoom` / `north_greece_zoom`; `3 h` (`3-72 h`), `6 h` (`78-144 h`) for `europe_zoom` / `euro_atlantic`. Overlaid with MSLP isobars. |
| `precip24h` | `aigfs`, `aifs` | `mm/24h` | Rolling 24-hour accumulated precipitation. |
| `precip_24h` | `ukmo` | `mm/24h` | Rolling 24-hour accumulated precipitation. |
| `accum_precip` | `aigfs`, `aifs`, `ukmo` | `mm` | Cumulative precipitation from `0 h` to the forecast step. |
| `snow6h` | `aifs` | `mm/6h` SWE | 6-hour snowfall water equivalent. |
| `snow24h` | `aifs` | `mm/24h` SWE | Rolling 24-hour snowfall water equivalent. |
| `accum_snow` | `aifs` | `mm` SWE | Cumulative snowfall water equivalent from `0 h` to the forecast step. |
| `snow_depth` | `ukmo` | `mm` SWE | Ground snowpack water equivalent (masked `< 0.5 mm`). |
| `dswe_24h` | `ukmo` | `mm/24h` SWE | 24-hour change in ground snowpack (`+` new accumulation, `-` melt/compaction; `|ΔSWE| < 0.5 mm` masked). |

## Wind, gusts and upper-air flow

| Slug | Models | Units | Description |
| :--- | :--- | :--- | :--- |
| `wind10m` | `aigfs`, `aifs`, `ukmo` | `km/h` | 10 m wind speed (with Beaufort scale markers on the colorbar) and direction arrows for winds `>= 1 km/h`. |
| `gust6h_max` | `ukmo` | `km/h` | Maximum 10 m wind gust over the preceding 6 hours (with Beaufort scale markers). |
| `wind850` | `ukmo` | `km/h` | 850 hPa wind speed and streamlines. |
| `wind700` | `ukmo` | `km/h` | 700 hPa wind speed and streamlines. |
| `wind500` | `ukmo` | `km/h` | 500 hPa wind speed, streamlines, and Z500 contours. |
| `wind_850_500` | `ukmo` | `km/h` | Hydrostatic mass-weighted mean wind across 850-500 hPa (50 hPa trapezoidal integration); approximates convective cell steering flow. |
| `jet300` | `aigfs`, `aifs`, `ukmo` | `km/h` | 300 hPa jet stream speed with Z500 contours and jet-core arrows (`>= 90 km/h` in NOAA/ECMWF, `>= 110 km/h` in UKMO). |

## Upper-air humidity

| Slug | Models | Units | Description |
| :--- | :--- | :--- | :--- |
| `rh850` | `ukmo` | `%` | 850 hPa relative humidity and streamlines. |
| `rh700` | `ukmo` | `%` | 700 hPa relative humidity and streamlines. |
| `rh500` | `ukmo` | `%` | 500 hPa relative humidity and streamlines. |
| `rh_850_500` | `ukmo` | `%` | Hydrostatic mass-weighted mean relative humidity across 850-500 hPa with mean streamlines. |

## Convection, instability and wind shear

| Slug | Models | Units | Description |
| :--- | :--- | :--- | :--- |
| `mlcape` | `ukmo` | `J/kg` | Lowest-500 m mixed-layer CAPE (masked `< 25 J/kg`). |
| `mlcin` | `ukmo` | `J/kg` | Lowest-500 m mixed-layer CIN (negative values; grey where no LFC exists). |
| `lapse_700_500` | `ukmo` | `°C/km` | 700-500 hPa mid-level temperature lapse rate (`-dT/dz`). |
| `lapse_850_500` | `ukmo` | `°C/km` | 850-500 hPa temperature lapse rate (`-dT/dz`). |
| `shear_0_1km` | `ukmo` | `m/s` | Low-level bulk wind shear `|V(1 km AGL) - V(10 m)|`, with dashed contour at `10 m/s` (~19 kt). |
| `shear_0_3km` | `ukmo` | `m/s` | Lower-mid bulk wind shear `|V(3 km AGL) - V(10 m)|`, with dashed contour at `15 m/s` (~29 kt). |
| `shear_0_6km` | `ukmo` | `m/s` | Deep-layer bulk wind shear `|V(6 km AGL) - V(10 m)|`, with dashed contour at `20 m/s` (~39 kt). |

## Dynamics (vorticity, advection and vertical motion)

| Slug | Models | Units | Description |
| :--- | :--- | :--- | :--- |
| `vort850` | `ukmo` | `10⁻⁵ s⁻¹` | 850 hPa spherical relative vorticity `ζ` with streamlines (positive is cyclonic in the Northern Hemisphere). |
| `vort700` | `ukmo` | `10⁻⁵ s⁻¹` | 700 hPa spherical relative vorticity `ζ` with streamlines. |
| `vort500` | `ukmo` | `10⁻⁵ s⁻¹` | 500 hPa spherical relative vorticity `ζ` with streamlines. |
| `tadv_850` | `ukmo` | `K/h` | Horizontal 850 hPa temperature advection `-V · ∇T` (positive = warm advection, negative = cold advection). |
| `pva_500` | `ukmo` | `10⁻⁹ s⁻²` | Synoptically smoothed 500 hPa absolute vorticity advection `-V · ∇(ζ + f)` (positive = PVA / QG ascent forcing, negative = NVA / subsidence forcing). |
| `vv850` | `ukmo` | `cm/s` | 850 hPa geometric vertical velocity `w` (`+` upward motion, `-` subsidence; not pressure velocity `ω` in Pa/s). |
| `vv700` | `ukmo` | `cm/s` | 700 hPa geometric vertical velocity `w` (`+` upward motion, `-` subsidence). |
| `vv500` | `ukmo` | `cm/s` | 500 hPa geometric vertical velocity `w` (`+` upward motion, `-` subsidence). |

## Clouds, fog, visibility, radiation and terrain

| Slug | Models | Units | Description |
| :--- | :--- | :--- | :--- |
| `total_cloud` | `ukmo` | `%` | Total cloud cover fraction. |
| `low_cloud` | `ukmo` | `%` | Low-level cloud fraction. |
| `medium_cloud` | `ukmo` | `%` | Mid-level cloud fraction. |
| `high_cloud` | `ukmo` | `%` | High-level cloud fraction. |
| `convective_cloud` | `ukmo` | `%` | Convective cloud cover fraction. |
| `cloud_below_1000ft` | `ukmo` | `%` | Cloud fraction with base below 1000 ft AGL. |
| `fog` | `ukmo` | `%` | Screen-level (`1.5 m`) fog area fraction. |
| `visibility` | `ukmo` | `km` | Screen-level (`1.5 m`) horizontal visibility with dashed `1.0 km` WMO fog contour. |
| `solar` | `ukmo` | `W/m²` | Surface downwelling shortwave irradiance (`< 5 W/m²` unshaded). |
| `topography` | `ukmo` | `m ASL` | Static model orography (rendered once per run at step 0). |

## Ensemble products (`hgefs` and `aifs-ens`)

Ensemble probabilities are masked below `5%`.

| Slug | Models | Units | Description |
| :--- | :--- | :--- | :--- |
| `z500_mslp_mean` | `hgefs`, `aifs-ens` | `dam`, `hPa` | Ensemble mean Z500 and MSLP. |
| `t500_mean` | `hgefs`, `aifs-ens` | `°C` | Ensemble mean 500 hPa temperature and Z500 contours. |
| `t850_mean` | `hgefs`, `aifs-ens` | `°C` | Ensemble mean 850 hPa temperature. |
| `t2m_mean` | `hgefs`, `aifs-ens` | `°C` | Ensemble mean 2 m air temperature. |
| `precip6h_mean` | `hgefs`, `aifs-ens` | `mm/6h` | Ensemble mean 6-hour precipitation with mean MSLP isobars. |
| `precip24h_mean` | `hgefs`, `aifs-ens` | `mm/24h` | Ensemble mean rolling 24-hour precipitation. |
| `accum_precip_mean` | `hgefs`, `aifs-ens` | `mm` | Ensemble mean cumulative precipitation from `0 h`. |
| `snow6h_mean` | `aifs-ens` | `mm/6h` SWE | Ensemble mean 6-hour snowfall water equivalent. |
| `snow24h_mean` | `aifs-ens` | `mm/24h` SWE | Ensemble mean rolling 24-hour snowfall water equivalent. |
| `accum_snow_mean` | `aifs-ens` | `mm` SWE | Ensemble mean cumulative snowfall water equivalent from `0 h`. |
| `z500_anom_mean` | `aifs-ens` | `dam` | Ensemble mean Z500 anomaly vs. ERA5 1990-2019. |
| `t850_anom_mean` | `aifs-ens` | `°C` | Ensemble mean T850 anomaly vs. ERA5 1990-2019. |
| `t2m_anom_mean` | `aifs-ens` | `°C` | Ensemble mean T2m anomaly vs. ERA5 1990-2019. |
| `z500_spread` | `hgefs`, `aifs-ens` | `dam` | Ensemble standard deviation of Z500 over mean Z500 contours. |
| `t850_spread` | `hgefs`, `aifs-ens` | `°C` | Ensemble standard deviation of 850 hPa temperature over mean T850 contours. |
| `mslp_spread` | `hgefs`, `aifs-ens` | `hPa` | Ensemble standard deviation of MSLP over mean MSLP isobars. |
| `precip24h_prob` | `aifs-ens` | `%` | Probability of 24 h precipitation `>= 1, 10, 25, 50 mm` (`ge1mm`, `ge10mm`, `ge25mm`, `ge50mm`) with mean MSLP contours. |
| `frost_prob` | `aifs-ens` | `%` | Probability of `T2m < 0 °C` with dashed mean `0 °C` contour. |
| `wind10m_prob` | `aifs-ens` | `%` | Probability of 10 m wind `>= 10 m/s` (`36 km/h`, `ge10ms`) and `>= 15 m/s` (`54 km/h`, `ge15ms`) with mean MSLP contours. |
