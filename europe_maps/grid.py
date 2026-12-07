#!/usr/bin/env python3
"""
Grid Normalization, Map Projectors (`europe_zoom`, `euro_atlantic`, `greece_zoom`, `arctic_polar`),
Vector Geometry Loaders (50m & 10m with Interior Holes + Lakes), Cartesian Polar Winds,
and Reprojection for the Europe Synoptic Gallery.
"""

import json
import logging
import math
from pathlib import Path

import numpy as np
import pygrib
from scipy.ndimage import gaussian_filter, map_coordinates

logger = logging.getLogger("europe_maps.grid")

# ---------------------------------------------------------------------------
# Paths & Grid Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BASE_DIR / "assets"

EU_COASTLINE_PATH = ASSETS_DIR / "ne_50m_coastline.geojson"
EU_BORDERS_PATH = ASSETS_DIR / "ne_50m_borders.geojson"
EU_LAND_PATH = ASSETS_DIR / "ne_50m_land.geojson"
EU_LAKES_PATH = ASSETS_DIR / "ne_50m_lakes.geojson"

# Backward-compatible aliases
COASTLINE_PATH = EU_COASTLINE_PATH
BORDERS_PATH = EU_BORDERS_PATH
LAND_PATH = EU_LAND_PATH

GR_COASTLINE_PATH = ASSETS_DIR / "ne_10m_balkan_coastline.geojson"
GR_BORDERS_PATH = ASSETS_DIR / "ne_10m_balkan_borders.geojson"
GR_LAND_PATH = ASSETS_DIR / "ne_10m_balkan_land.geojson"
GR_LAKES_PATH = ASSETS_DIR / "ne_10m_balkan_lakes.geojson"
GR_RIVERS_PATH = ASSETS_DIR / "ne_10m_balkan_rivers.geojson"
GR_PREFECTURES_PATH = ASSETS_DIR / "greece_prefectures.geojson"

LOGO_PATH = ASSETS_DIR / "logo.png"
SQLOGO_PATH = ASSETS_DIR / "sqlogo.png"

DEFAULT_OUT_ROOT = BASE_DIR / "europe_gallery"

# Northern Hemisphere cache slice: 341 rows (+5.0N..+90.0N, south-to-north) x 1440 cols (-180.0..+179.75)
NH_ROW_START = 380
NH_LAT_MIN = 5.0
NH_N_ROWS = 341

# Version 1 (`europe_zoom`): Spherical Lambert Conformal Conic (LCC) centered on Europe (15E, 48N)
LCC_LON0_DEG = 15.0
LCC_LAT0_DEG = 48.0
LCC_LAT1_DEG = 35.0
LCC_LAT2_DEG = 60.0
EARTH_R_KM = 6371.0
LCC_X_MIN, LCC_X_MAX = -2650.0, 2550.0
LCC_Y_MIN, LCC_Y_MAX = -1950.0, 1950.0
LCC_GRID_NX = 960
LCC_GRID_NY = 720
LCC_FIG_W_IN = 8.00
LCC_FIG_H_IN = 7.25
FIG_DPI = 200  # europe_zoom & greece_zoom -> 1600x1450 px; euro_atlantic -> 1600x1210 px

# Version 2 (`euro_atlantic`): Wide North Polar Stereographic centered at 6E (1600x1210 px)
PS_MAP_W = 768.0
PS_Y_BOTTOM = 6.0
PS_Y_TOP = 470.0
PS_LON0_DEG = 6.0
PS_X0 = 368.0
PS_Y0 = -15.0
PS_SCX = 872.0
PS_SCY = 872.0
PS_GRID_NX = 900
PS_GRID_NY = 560
PS_FIG_W_IN = 8.00
PS_FIG_H_IN = 6.05

VIEW_NAMES = ("europe_zoom", "euro_atlantic", "greece_zoom")
POLAR_VIEW_NAME = "arctic_polar"
ALL_VIEW_NAMES = ("europe_zoom", "euro_atlantic", "greece_zoom", "arctic_polar")


def kmh_to_beaufort(kmh: float) -> int:
    thresholds = [1, 6, 12, 20, 29, 39, 50, 62, 75, 89, 103, 118]
    for bf, thr in enumerate(thresholds):
        if kmh < thr:
            return bf
    return 12


# ---------------------------------------------------------------------------
# Global 0.25 deg GRIB2 Normalization Helper
# ---------------------------------------------------------------------------
def decode_grib_to_nh(msg_bytes: bytes, fill_value: float = float("nan")) -> np.ndarray:
    """
    Decode a single global 0.25 deg GRIB2 message into a contiguous Northern-Hemisphere
    float32 array of shape (341, 1440):
      - Latitude index 0..340  -> +5.0 N .. +90.0 N (south-to-north)
      - Longitude index 0..1439 -> -180.0 .. +179.75 E

    Handles BOTH NOAA NOMADS (0..359.75E) and ECMWF Open Data (+90..-90N, -180..+179.75E).
    Masked GRIB cells default to `NaN` (pass `fill_value=0.0` explicitly for precip/probs).
    """
    grb = pygrib.fromstring(msg_bytes)
    vals = grb.values
    if np.ma.isMaskedArray(vals):
        n_masked = int(np.ma.count_masked(vals))
        if n_masked > 0 and np.isnan(fill_value):
            logger.warning("GRIB2 message has %d masked cells; filling with NaN.", n_masked)
        arr = np.ma.filled(vals, fill_value).astype(np.float32)
    else:
        arr = np.asarray(vals, dtype=np.float32)

    try:
        lat_first = float(grb["latitudeOfFirstGridPointInDegrees"])
        lon_first = float(grb["longitudeOfFirstGridPointInDegrees"])
    except Exception:
        lats, lons = grb.latlons()
        lat_first = float(lats[0, 0])
        lon_first = float(lons[0, 0])

    if lat_first > 0.0:
        nh = arr[:NH_N_ROWS, :][::-1, :]
    else:
        nh = arr[NH_ROW_START:, :]

    if abs(lon_first) < 1.0:
        nh = np.roll(nh, nh.shape[1] // 2, axis=1)

    return np.ascontiguousarray(nh, dtype=np.float32)


# ---------------------------------------------------------------------------
# Map Projectors (`europe_zoom`, `euro_atlantic`, `greece_zoom`)
# ---------------------------------------------------------------------------
class BaseEuropeProjector:
    """Shared Northern-Hemisphere reprojection and Natural Earth geometry loader."""

    view_name: str
    domain_badge: str
    fig_w_in: float = LCC_FIG_W_IN
    fig_h_in: float = LCC_FIG_H_IN
    lon0_deg: float = 0.0
    lat0_deg: float = 0.0
    lat1_deg: float = 0.0
    lat2_deg: float = 0.0
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    grid_nx: int
    grid_ny: int
    dx_km: float
    dy_km: float
    isobar_step: int
    mslp_major_step: int
    mslp_minor_step: int
    quiver_stride_w10: int
    quiver_stride_jet: int
    hl_nbr: int
    hl_min_sep: float
    hl_prominence: float
    hl_h_min: float
    hl_l_max: float
    hl_margin_x: int
    hl_margin_y: int
    hl_dy_letter: float
    hl_dy_val: float
    x_1d: np.ndarray
    y_1d: np.ndarray
    xx: np.ndarray
    yy: np.ndarray
    lon_2d: np.ndarray
    lat_2d: np.ndarray
    row_nh: np.ndarray
    col_nh: np.ndarray
    rot_angle_rad: np.ndarray
    land_polys: list[np.ndarray]
    lake_polys: list[np.ndarray]
    river_segs: list[np.ndarray]
    prefecture_segs: list[np.ndarray]
    coast_segs: list[np.ndarray]
    border_segs: list[np.ndarray]
    graticule_segs: list[np.ndarray]

    def forward(self, lon_deg: np.ndarray, lat_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def inverse(self, x_map: np.ndarray, y_map: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def smooth_for_contours(self, field: np.ndarray, smooth_km: float) -> np.ndarray:
        """Apply physical-scale Gaussian smoothing strictly for contour-line curves (NaN-safe)."""
        sigma_y = max(0.75, smooth_km / self.dy_km)
        sigma_x = max(0.75, smooth_km / self.dx_km)
        if np.isnan(field).any():
            valid = np.isfinite(field)
            num = gaussian_filter(np.where(valid, field, 0.0).astype(np.float32), sigma=(sigma_y, sigma_x))
            den = gaussian_filter(valid.astype(np.float32), sigma=(sigma_y, sigma_x))
            return np.where(den > 1e-4, num / np.maximum(den, 1e-4), np.nan).astype(np.float32)
        return gaussian_filter(field, sigma=(sigma_y, sigma_x))

    def _init_lcc(
        self,
        coast_path: Path,
        border_path: Path,
        land_path: Path,
        lake_path: Path | None,
        river_path: Path | None,
        prefecture_path: Path | None,
        lon_range: tuple[float, float],
        lat_range: tuple[float, float],
        grat_lat_step: int,
        grat_lon_step: int,
        pad: float,
        jump_thresh: float,
    ) -> None:
        phi0 = math.radians(self.lat0_deg)
        phi1 = math.radians(self.lat1_deg)
        phi2 = math.radians(self.lat2_deg)
        self.lon0 = math.radians(self.lon0_deg)

        self.n = math.log(math.cos(phi1) / math.cos(phi2)) / math.log(
            math.tan(math.pi / 4.0 + phi2 / 2.0) / math.tan(math.pi / 4.0 + phi1 / 2.0)
        )
        self.F = math.cos(phi1) * (math.tan(math.pi / 4.0 + phi1 / 2.0) ** self.n) / self.n
        self.rho0 = EARTH_R_KM * self.F / (math.tan(math.pi / 4.0 + phi0 / 2.0) ** self.n)

        self.x_1d = np.linspace(self.x_min, self.x_max, self.grid_nx)
        self.y_1d = np.linspace(self.y_min, self.y_max, self.grid_ny)
        self.xx, self.yy = np.meshgrid(self.x_1d, self.y_1d)
        self.dx_km = (self.x_max - self.x_min) / float(self.grid_nx - 1)
        self.dy_km = (self.y_max - self.y_min) / float(self.grid_ny - 1)

        lon_deg, lat_deg = self.inverse(self.xx, self.yy)
        self.lon_2d = lon_deg
        self.lat_2d = lat_deg

        self.row_nh = np.clip((lat_deg - NH_LAT_MIN) / 0.25, 0.0, float(NH_N_ROWS - 1))
        self.col_nh = np.clip((lon_deg + 180.0) / 0.25, 0.0, 1440.0)

        dlon_rad = (np.radians(lon_deg) - self.lon0 + math.pi) % (2.0 * math.pi) - math.pi
        self.rot_angle_rad = self.n * dlon_rad

        self.land_polys, land_holes = self._load_polygons_with_holes(land_path, pad, jump_thresh, lon_range, lat_range)
        self.lake_polys = self._load_polygons(lake_path, pad, jump_thresh, lon_range, lat_range) if lake_path else []
        if land_holes:
            self.lake_polys.extend(land_holes)
        self.river_segs = self._load_lines(river_path, pad, jump_thresh, lon_range, lat_range) if river_path else []
        self.prefecture_segs = (
            self._load_polygon_outlines(prefecture_path, pad, jump_thresh, lon_range, lat_range)
            if (prefecture_path is not None and prefecture_path.exists())
            else []
        )
        self.coast_segs = self._load_lines(coast_path, pad, jump_thresh, lon_range, lat_range)
        self.border_segs = self._load_lines(border_path, pad, jump_thresh, lon_range, lat_range)
        self.graticule_segs = self._build_graticules(pad, jump_thresh, grat_lat_step, grat_lon_step)

    def _split_projected_coords(
        self, arr: np.ndarray, pad: float, jump_thresh: float, lon_range: tuple[float, float], lat_range: tuple[float, float],
    ) -> list[np.ndarray]:
        if arr.ndim != 2 or len(arr) < 2:
            return []
        if arr[:, 1].max() < lat_range[0] or arr[:, 1].min() > lat_range[1]:
            return []
        if arr[:, 0].max() < lon_range[0] or arr[:, 0].min() > lon_range[1]:
            return []
        x, y = self.forward(arr[:, 0], arr[:, 1])
        in_box = (x >= self.x_min - pad) & (x <= self.x_max + pad) & (y >= self.y_min - pad) & (y <= self.y_max + pad)
        if not np.any(in_box):
            return []
        jumps = np.hypot(np.diff(x), np.diff(y)) > jump_thresh
        if np.any(jumps):
            idxs = np.where(jumps)[0] + 1
            return [np.column_stack([sx, sy]) for sx, sy in zip(np.split(x, idxs), np.split(y, idxs)) if len(sx) >= 2]
        return [np.column_stack([x, y])]

    def _build_graticules(self, pad: float, jump_thresh: float, lat_step: int, lon_step: int) -> list[np.ndarray]:
        segs: list[np.ndarray] = []

        def _clip_split(x: np.ndarray, y: np.ndarray) -> None:
            in_box = (
                (x >= self.x_min - pad)
                & (x <= self.x_max + pad)
                & (y >= self.y_min - pad)
                & (y <= self.y_max + pad)
            )
            if not np.any(in_box):
                return
            jumps = np.hypot(np.diff(x), np.diff(y)) > jump_thresh
            if np.any(jumps):
                idxs = np.where(jumps)[0] + 1
                for sx, sy in zip(np.split(x, idxs), np.split(y, idxs)):
                    if len(sx) >= 2:
                        segs.append(np.column_stack([sx, sy]))
            else:
                segs.append(np.column_stack([x, y]))

        lon_samples = np.arange(-180.0, 180.5, 0.5)
        for lat_val in range(20, 85, lat_step):
            x, y = self.forward(lon_samples, np.full_like(lon_samples, float(lat_val)))
            _clip_split(x, y)

        lat_samples = np.arange(15.0, 88.5, 0.5)
        for lon_val in range(-160, 185, lon_step):
            x, y = self.forward(np.full_like(lat_samples, float(lon_val)), lat_samples)
            _clip_split(x, y)

        return segs

    def reproject(self, nh_arr: np.ndarray, order: int = 3, non_negative: bool = False) -> np.ndarray:
        """Reproject NH grid with symmetric 4-column periodic wrap across +-180E and NaN-safe fallback."""
        pad_w = 4
        padded = np.concatenate([nh_arr[:, -pad_w:], nh_arr, nh_arr[:, :pad_w]], axis=1)
        coords = [self.row_nh, self.col_nh + float(pad_w)]
        if np.isnan(padded).any():
            finite = np.isfinite(padded)
            vals0 = np.where(finite, padded, 0.0).astype(np.float32)
            weights = finite.astype(np.float32)
            num = map_coordinates(vals0, coords, order=1, mode="nearest")
            den = map_coordinates(weights, coords, order=1, mode="nearest")
            out = np.where(den > 1e-4, num / np.maximum(den, 1e-4), np.nan)
        else:
            out = map_coordinates(padded, coords, order=order, mode="nearest")
        if non_negative:
            out = np.where(np.isnan(out), np.nan, np.maximum(out, 0.0))
        return out.astype(np.float32)

    def rotate_vectors(self, u_field: np.ndarray, v_field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cos_t = np.cos(self.rot_angle_rad)
        sin_t = np.sin(self.rot_angle_rad)
        u_map = u_field * cos_t - v_field * sin_t
        v_map = u_field * sin_t + v_field * cos_t
        return u_map.astype(np.float32), v_map.astype(np.float32)

    def _init_nh_ps_rotation(self) -> None:
        lon_nh_rad = np.radians(np.linspace(-180.0, 179.75, 1440, dtype=np.float64))[None, :]
        dlon_nh = (lon_nh_rad - self.lon0 + math.pi) % (2.0 * math.pi) - math.pi
        self._nh_cos = np.cos(dlon_nh).astype(np.float32)
        self._nh_sin = np.sin(dlon_nh).astype(np.float32)

    def _project_wind_ps(self, u_nh: np.ndarray, v_nh: np.ndarray, order: int = 3) -> tuple[np.ndarray, np.ndarray]:
        """Rotate winds to continuous polar-stereographic Cartesian axes BEFORE spline interpolation."""
        u_ps = u_nh * self._nh_cos - v_nh * self._nh_sin
        v_ps = u_nh * self._nh_sin + v_nh * self._nh_cos
        return self.reproject(u_ps, order=order), self.reproject(v_ps, order=order)

    def project_wind(self, u_nh: np.ndarray, v_nh: np.ndarray, order: int = 3) -> tuple[np.ndarray, np.ndarray]:
        u_p = self.reproject(u_nh, order=order)
        v_p = self.reproject(v_nh, order=order)
        return self.rotate_vectors(u_p, v_p)

    def _load_lines(
        self, path: Path, pad: float, jump_thresh: float, lon_range: tuple[float, float], lat_range: tuple[float, float],
    ) -> list[np.ndarray]:
        gj = json.loads(path.read_text(encoding="utf-8"))
        segs: list[np.ndarray] = []
        for feat in gj["features"]:
            geom = feat.get("geometry")
            if not geom:
                continue
            gtype = geom["type"]
            lines = (
                [geom["coordinates"]]
                if gtype == "LineString"
                else (geom["coordinates"] if gtype == "MultiLineString" else [])
            )
            for coords in lines:
                arr = np.asarray(coords, dtype=np.float64)
                segs.extend(self._split_projected_coords(arr, pad, jump_thresh, lon_range, lat_range))
        return segs

    def _load_polygon_outlines(
        self, path: Path, pad: float, jump_thresh: float, lon_range: tuple[float, float], lat_range: tuple[float, float],
    ) -> list[np.ndarray]:
        gj = json.loads(path.read_text(encoding="utf-8"))
        segs: list[np.ndarray] = []
        for feat in gj.get("features", []):
            geom = feat.get("geometry")
            if not geom:
                continue
            gt = geom["type"]
            rings = (
                [geom["coordinates"][0]]
                if gt == "Polygon"
                else ([p[0] for p in geom["coordinates"]] if gt == "MultiPolygon" else [])
            )
            for ring in rings:
                arr = np.asarray(ring, dtype=np.float64)
                segs.extend(self._split_projected_coords(arr, pad, jump_thresh, lon_range, lat_range))
        return segs

    def _project_polygon_ring(
        self, ring: list, pad: float, jump_thresh: float, lon_range: tuple[float, float], lat_range: tuple[float, float],
    ) -> np.ndarray | None:
        arr = np.asarray(ring, dtype=np.float64)
        if arr.ndim != 2 or len(arr) < 3:
            return None
        if arr[:, 1].max() < lat_range[0] or arr[:, 1].min() > lat_range[1]:
            return None
        if arr[:, 0].max() < lon_range[0] or arr[:, 0].min() > lon_range[1]:
            return None
        x, y = self.forward(arr[:, 0], arr[:, 1])
        in_box = (x >= self.x_min - pad) & (x <= self.x_max + pad) & (y >= self.y_min - pad) & (y <= self.y_max + pad)
        if np.any(in_box) and np.hypot(np.diff(x), np.diff(y)).max() < jump_thresh:
            return np.column_stack([x, y])
        return None

    def _load_polygons_with_holes(
        self, path: Path, pad: float, jump_thresh: float, lon_range: tuple[float, float], lat_range: tuple[float, float],
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Load exterior polygon rings and interior holes (e.g. Caspian Sea in Natural Earth land)."""
        gj = json.loads(path.read_text(encoding="utf-8"))
        polys: list[np.ndarray] = []
        holes: list[np.ndarray] = []
        for feat in gj["features"]:
            geom = feat.get("geometry")
            if not geom:
                continue
            gt = geom["type"]
            poly_list = (
                [geom["coordinates"]] if gt == "Polygon"
                else (geom["coordinates"] if gt == "MultiPolygon" else [])
            )
            for poly in poly_list:
                if not poly:
                    continue
                ext_p = self._project_polygon_ring(poly[0], pad, jump_thresh, lon_range, lat_range)
                if ext_p is not None:
                    polys.append(ext_p)
                for hole_ring in poly[1:]:
                    hole_p = self._project_polygon_ring(hole_ring, pad, jump_thresh, lon_range, lat_range)
                    if hole_p is not None:
                        holes.append(hole_p)
        return polys, holes

    def _load_polygons(
        self, path: Path, pad: float, jump_thresh: float, lon_range: tuple[float, float], lat_range: tuple[float, float],
    ) -> list[np.ndarray]:
        polys, _ = self._load_polygons_with_holes(path, pad, jump_thresh, lon_range, lat_range)
        return polys


class _BaseLCCProjector(BaseEuropeProjector):
    def forward(self, lon_deg: np.ndarray, lat_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lat_clip = np.clip(lat_deg, -85.0, 89.5)
        phi = np.radians(lat_clip)
        lam = np.radians(lon_deg)
        dlon = (lam - self.lon0 + math.pi) % (2.0 * math.pi) - math.pi
        rho = EARTH_R_KM * self.F / np.power(np.tan(math.pi / 4.0 + phi / 2.0), self.n)
        theta = self.n * dlon
        return rho * np.sin(theta), self.rho0 - rho * np.cos(theta)

    def inverse(self, x_km: np.ndarray, y_km: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rho = np.sign(self.n) * np.hypot(x_km, self.rho0 - y_km)
        theta = np.arctan2(x_km, self.rho0 - y_km)
        phi = 2.0 * np.arctan(np.power((EARTH_R_KM * self.F) / np.maximum(rho, 1e-6), 1.0 / self.n)) - (
            math.pi / 2.0
        )
        lam = self.lon0 + theta / self.n
        return (np.degrees(lam) + 180.0) % 360.0 - 180.0, np.degrees(phi)


class EuropeLCCProjector(_BaseLCCProjector):
    """Version 1 (`europe_zoom`): Spherical Lambert Conformal Conic (15E, 48N)."""

    view_name = "europe_zoom"
    domain_badge = "EUROPE ZOOM"
    lon0_deg, lat0_deg, lat1_deg, lat2_deg = LCC_LON0_DEG, LCC_LAT0_DEG, LCC_LAT1_DEG, LCC_LAT2_DEG
    x_min, x_max = LCC_X_MIN, LCC_X_MAX
    y_min, y_max = LCC_Y_MIN, LCC_Y_MAX
    grid_nx, grid_ny = LCC_GRID_NX, LCC_GRID_NY
    isobar_step = 4
    mslp_major_step = 4
    mslp_minor_step = 2
    quiver_stride_w10 = 30
    quiver_stride_jet = 34
    hl_nbr = 109
    hl_min_sep = 130.0
    hl_prominence = 1.5
    hl_h_min = 1018.0
    hl_l_max = 1012.0
    hl_margin_x = 36
    hl_margin_y = 28
    hl_dy_letter = 42.0
    hl_dy_val = -82.0

    def __init__(self, include_prefectures: bool = True) -> None:
        self._init_lcc(
            EU_COASTLINE_PATH, EU_BORDERS_PATH, EU_LAND_PATH,
            EU_LAKES_PATH if EU_LAKES_PATH.exists() else None, None, None,
            lon_range=(-105.0, 105.0), lat_range=(12.0, 82.0),
            grat_lat_step=10, grat_lon_step=20, pad=260.0, jump_thresh=1200.0,
        )


class GreeceLCCProjector(_BaseLCCProjector):
    """Version 3 (`greece_zoom`): Regional Greece LCC (23.7E, 38.4N, 1:10m vectors)."""

    view_name = "greece_zoom"
    domain_badge = "GREECE"
    lon0_deg, lat0_deg, lat1_deg, lat2_deg = 23.7, 38.4, 35.0, 41.5
    x_min, x_max = -680.0, 680.0
    y_min, y_max = -525.0, 525.0
    grid_nx, grid_ny = 680, 525
    isobar_step = 1
    mslp_major_step = 2
    mslp_minor_step = 1
    quiver_stride_w10 = 26
    quiver_stride_jet = 28
    hl_nbr = 95
    hl_min_sep = 115.0
    hl_prominence = 0.8
    hl_h_min = 1015.0
    hl_l_max = 1014.0
    hl_margin_x = 30
    hl_margin_y = 24
    hl_dy_letter = 12.0
    hl_dy_val = -22.0

    def __init__(self, include_prefectures: bool = True) -> None:
        self._init_lcc(
            GR_COASTLINE_PATH, GR_BORDERS_PATH, GR_LAND_PATH, GR_LAKES_PATH, GR_RIVERS_PATH,
            GR_PREFECTURES_PATH if include_prefectures else None,
            lon_range=(12.0, 35.0), lat_range=(31.0, 46.0),
            grat_lat_step=2, grat_lon_step=2, pad=90.0, jump_thresh=400.0,
        )


class EuroAtlanticPSProjector(BaseEuropeProjector):
    """Version 2 (`euro_atlantic`): Wide North Polar Stereographic centered at 6E."""

    view_name = "euro_atlantic"
    domain_badge = "EURO-ATLANTIC"
    fig_w_in, fig_h_in = PS_FIG_W_IN, PS_FIG_H_IN
    x_min, x_max = 0.0, PS_MAP_W
    y_min, y_max = PS_Y_BOTTOM, PS_Y_TOP
    grid_nx, grid_ny = PS_GRID_NX, PS_GRID_NY
    isobar_step = 5
    mslp_major_step = 5
    mslp_minor_step = 5
    quiver_stride_w10 = 28
    quiver_stride_jet = 30
    hl_nbr = 85
    hl_min_sep = 105.0
    hl_prominence = 2.0
    hl_h_min = 1018.0
    hl_l_max = 1010.0
    hl_margin_x = 28
    hl_margin_y = 36
    hl_dy_letter = 8.5
    hl_dy_val = -13.5

    def __init__(self, include_prefectures: bool = True) -> None:
        self.lon0 = math.radians(PS_LON0_DEG)
        self.x_1d = np.linspace(self.x_min, self.x_max, self.grid_nx)
        self.y_1d = np.linspace(self.y_min, self.y_max, self.grid_ny)
        self.xx, self.yy = np.meshgrid(self.x_1d, self.y_1d)
        self.dx_km = 10.9
        self.dy_km = 10.7

        lon_deg, lat_deg = self.inverse(self.xx, self.yy)
        self.lon_2d = lon_deg
        self.lat_2d = lat_deg

        self.row_nh = np.clip((lat_deg - NH_LAT_MIN) / 0.25, 0.0, float(NH_N_ROWS - 1))
        self.col_nh = np.clip((lon_deg + 180.0) / 0.25, 0.0, 1440.0)

        self.rot_angle_rad = (np.radians(lon_deg) - self.lon0 + math.pi) % (2.0 * math.pi) - math.pi
        self._init_nh_ps_rotation()

        self.land_polys, self.lake_polys = self._load_polygons_with_holes(
            EU_LAND_PATH, pad=45.0, jump_thresh=180.0, lon_range=(-180.0, 180.0), lat_range=(8.0, 90.0),
        )
        if EU_LAKES_PATH.exists():
            self.lake_polys.extend(
                self._load_polygons(EU_LAKES_PATH, pad=45.0, jump_thresh=180.0, lon_range=(-180.0, 180.0), lat_range=(8.0, 90.0))
            )
        self.river_segs = []
        self.prefecture_segs = []
        self.coast_segs = self._load_lines(
            EU_COASTLINE_PATH, pad=35.0, jump_thresh=120.0, lon_range=(-180.0, 180.0), lat_range=(8.0, 90.0),
        )
        self.border_segs = self._load_lines(
            EU_BORDERS_PATH, pad=35.0, jump_thresh=120.0, lon_range=(-180.0, 180.0), lat_range=(8.0, 90.0),
        )
        self.graticule_segs = self._build_graticules(pad=25.0, jump_thresh=120.0, lat_step=10, lon_step=20)

    def forward(self, lon_deg: np.ndarray, lat_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dlon = (np.radians(lon_deg) - self.lon0 + math.pi) % (2.0 * math.pi) - math.pi
        phi = np.radians(np.clip(lat_deg, 5.0, 89.95))
        r = np.cos(phi) / np.maximum(1.0 + np.sin(phi), 1e-6)
        x_ps = r * np.sin(dlon)
        y_ps = -r * np.cos(dlon)
        x_map = PS_X0 + PS_SCX * x_ps
        v_top = PS_Y0 - PS_SCY * y_ps
        return x_map, PS_Y_TOP - v_top

    def inverse(self, x_map: np.ndarray, y_map: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v_top = PS_Y_TOP - y_map
        x_ps = (x_map - PS_X0) / PS_SCX
        y_ps = (PS_Y0 - v_top) / PS_SCY
        r = np.hypot(x_ps, y_ps)
        phi = (math.pi / 2.0) - 2.0 * np.arctan(r)
        lam = self.lon0 + np.arctan2(x_ps, -y_ps)
        return (np.degrees(lam) + 180.0) % 360.0 - 180.0, np.degrees(phi)

    def project_wind(self, u_nh: np.ndarray, v_nh: np.ndarray, order: int = 3) -> tuple[np.ndarray, np.ndarray]:
        return self._project_wind_ps(u_nh, v_nh, order=order)


class ArcticPolarProjector(BaseEuropeProjector):
    """Dedicated Circular Northern Hemisphere Polar Disc (`20°N–90°N`) for 10 hPa Polar Vortex."""

    view_name = "arctic_polar"
    domain_badge = "ARCTIC POLAR"
    fig_w_in = 8.00
    fig_h_in = 9.10
    x_min, x_max = -1.09, 1.09
    y_min, y_max = -1.09, 1.09
    grid_nx, grid_ny = 720, 720
    isobar_step = 5
    mslp_major_step = 5
    mslp_minor_step = 5
    quiver_stride_w10 = 32
    quiver_stride_jet = 30
    hl_nbr = 95
    hl_min_sep = 110.0
    hl_prominence = 18.0
    hl_h_min = 3090.0
    hl_l_max = 3040.0
    hl_margin_x = 28
    hl_margin_y = 28
    hl_dy_letter = 0.03
    hl_dy_val = -0.05

    def __init__(self, include_prefectures: bool = True) -> None:
        self.lon0 = math.radians(PS_LON0_DEG)
        phi_rim = math.radians(20.0)
        self.r_rim = math.cos(phi_rim) / (1.0 + math.sin(phi_rim))

        self.x_1d = np.linspace(self.x_min, self.x_max, self.grid_nx)
        self.y_1d = np.linspace(self.y_min, self.y_max, self.grid_ny)
        self.xx, self.yy = np.meshgrid(self.x_1d, self.y_1d)
        # Median metric spacing across disc (~17.8 km near pole to 26.6 km at 20N)
        self.dx_km = 21.3
        self.dy_km = 21.3

        lon_deg, lat_deg = self.inverse(self.xx, self.yy)
        self.lon_2d = lon_deg
        self.lat_2d = lat_deg
        self.disc_mask = np.hypot(self.xx, self.yy) <= 1.005

        self.row_nh = np.clip((lat_deg - NH_LAT_MIN) / 0.25, 0.0, float(NH_N_ROWS - 1))
        self.col_nh = np.clip((lon_deg + 180.0) / 0.25, 0.0, 1440.0)
        self.rot_angle_rad = (np.radians(lon_deg) - self.lon0 + math.pi) % (2.0 * math.pi) - math.pi
        self._init_nh_ps_rotation()

        self.land_polys, self.lake_polys = self._load_polygons_with_holes(
            EU_LAND_PATH, pad=0.12, jump_thresh=0.45, lon_range=(-180.0, 180.0), lat_range=(16.0, 90.0),
        )
        if EU_LAKES_PATH.exists():
            self.lake_polys.extend(
                self._load_polygons(EU_LAKES_PATH, pad=0.12, jump_thresh=0.45, lon_range=(-180.0, 180.0), lat_range=(16.0, 90.0))
            )
        self.river_segs = []
        self.prefecture_segs = []
        self.coast_segs = self._load_lines(
            EU_COASTLINE_PATH, pad=0.12, jump_thresh=0.45, lon_range=(-180.0, 180.0), lat_range=(16.0, 90.0),
        )
        self.border_segs = self._load_lines(
            EU_BORDERS_PATH, pad=0.12, jump_thresh=0.45, lon_range=(-180.0, 180.0), lat_range=(16.0, 90.0),
        )
        self.graticule_segs = self._build_polar_graticules()
        lon_ring = np.arange(-180.0, 181.0, 1.0)
        x60, y60 = self.forward(lon_ring, np.full_like(lon_ring, 60.0))
        self.lat60_ring = np.column_stack([x60, y60])

    def _build_polar_graticules(self) -> list[np.ndarray]:
        segs: list[np.ndarray] = []
        lon_ring = np.arange(-180.0, 181.0, 1.0)
        for lat_val in (30.0, 45.0, 75.0):
            x, y = self.forward(lon_ring, np.full_like(lon_ring, lat_val))
            segs.append(np.column_stack([x, y]))
        lat_ray = np.arange(20.0, 86.0, 1.0)
        for lon_val in range(-150, 185, 30):
            x, y = self.forward(np.full_like(lat_ray, float(lon_val)), lat_ray)
            segs.append(np.column_stack([x, y]))
        return segs

    def forward(self, lon_deg: np.ndarray, lat_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dlon = (np.radians(lon_deg) - self.lon0 + math.pi) % (2.0 * math.pi) - math.pi
        phi = np.radians(np.clip(lat_deg, 5.0, 89.95))
        r = (np.cos(phi) / np.maximum(1.0 + np.sin(phi), 1e-6)) / self.r_rim
        return r * np.sin(dlon), -r * np.cos(dlon)

    def inverse(self, x_map: np.ndarray, y_map: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = np.hypot(x_map, y_map) * self.r_rim
        phi = (math.pi / 2.0) - 2.0 * np.arctan(r)
        lam = self.lon0 + np.arctan2(x_map, -y_map)
        return (np.degrees(lam) + 180.0) % 360.0 - 180.0, np.degrees(phi)

    def project_wind(self, u_nh: np.ndarray, v_nh: np.ndarray, order: int = 3) -> tuple[np.ndarray, np.ndarray]:
        return self._project_wind_ps(u_nh, v_nh, order=order)


def normalize_view_arg(view_arg: str) -> str:
    aliases = {
        "both": "all",
        "europe": "europe_zoom",
        "greece": "greece_zoom",
    }
    return aliases.get(view_arg, view_arg)


def build_projectors(view_arg: str, include_prefectures: bool = True) -> dict[str, BaseEuropeProjector]:
    normalized = normalize_view_arg(view_arg)
    projectors: dict[str, BaseEuropeProjector] = {}
    if normalized in ("all", "europe_zoom"):
        projectors["europe_zoom"] = EuropeLCCProjector(include_prefectures=include_prefectures)
    if normalized in ("all", "euro_atlantic"):
        projectors["euro_atlantic"] = EuroAtlanticPSProjector(include_prefectures=include_prefectures)
    if normalized in ("all", "greece_zoom"):
        projectors["greece_zoom"] = GreeceLCCProjector(include_prefectures=include_prefectures)
    if normalized == "arctic_polar":
        projectors["arctic_polar"] = ArcticPolarProjector(include_prefectures=include_prefectures)
    if not projectors:
        raise ValueError(f"Unsupported view argument: {view_arg}")
    return projectors


def build_arctic_projector() -> ArcticPolarProjector:
    return ArcticPolarProjector()


_CAP_LATS_RAD = np.radians(np.arange(60.0, 90.01, 0.25, dtype=np.float64))
_CAP_COS_W = np.cos(_CAP_LATS_RAD)[:, None]
_ROW_60N = int(round((60.0 - NH_LAT_MIN) / 0.25))  # row 220 -> 60.0 deg N


def compute_ssw_diagnostics_nh(nh_fields: dict[str, np.ndarray]) -> dict[str, float]:
    """Compute WMO Sudden Stratospheric Warming diagnostics at 10 hPa (`ū(60°N)` m/s & polar cap `60–90°N` mean T)."""
    diag: dict[str, float] = {}
    if "u10hpa" in nh_fields:
        diag["u60_ms"] = float(np.nanmean(nh_fields["u10hpa"][_ROW_60N, :]))
    if "t10_c" in nh_fields:
        sub = nh_fields["t10_c"][_ROW_60N:, :]
        w = np.broadcast_to(_CAP_COS_W, sub.shape)
        valid = np.isfinite(sub)
        w_sum = float(np.sum(np.where(valid, w, 0.0)))
        if w_sum > 0.0:
            diag["tcap_c"] = float(np.sum(np.where(valid, w * sub, 0.0)) / w_sum)
    return diag


# ---------------------------------------------------------------------------
# Field Reprojection
# ---------------------------------------------------------------------------
def project_step_fields(
    proj: BaseEuropeProjector,
    nh_fields: dict[str, np.ndarray],
    keys: set[str] | None = None,
) -> dict[str, np.ndarray]:
    """Reproject requested (or all available) NH fields onto `proj` and rotate winds to map grid."""
    fields: dict[str, np.ndarray] = {}

    def _want(k: str) -> bool:
        return keys is None or k in keys

    for key in (
        "z500_dam", "mslp_hpa", "t500_c", "t850_c", "t2m_c",
        "t10_c", "z10_dam", "z500_anom_dam", "t850_anom_c", "t2m_anom_c",
    ):
        if key in nh_fields and _want(key):
            fields[key] = proj.reproject(nh_fields[key], order=3)

    for key in (
        "apcp_mm", "precip24h_mm", "accum_precip_mm",
        "snow6h_mm", "snow24h_mm", "accum_snow_mm",
        "z500_spr_dam", "t850_spr_c", "mslp_spr_hpa",
        "prob_ge1_pct", "prob_ge10_pct", "prob_ge25_pct", "prob_ge50_pct",
        "prob_frost_pct", "prob_w10_10_pct", "prob_w10_15_pct",
    ):
        if key in nh_fields and _want(key):
            arr = proj.reproject(nh_fields[key], order=1, non_negative=True)
            if key.startswith("prob_"):
                arr = np.clip(arr, 0.0, 100.0)
            fields[key] = arr

    if "u10" in nh_fields and "v10" in nh_fields and (
        keys is None or bool({"u10", "v10", "u10_map", "v10_map", "wspd10_kmh"} & keys)
    ):
        u10_r, v10_r = proj.project_wind(nh_fields["u10"], nh_fields["v10"], order=3)
        fields["u10_map"] = u10_r
        fields["v10_map"] = v10_r
        fields["wspd10_kmh"] = np.hypot(u10_r, v10_r).astype(np.float32) * 3.6

    if "u300" in nh_fields and "v300" in nh_fields and (
        keys is None or bool({"u300", "v300", "u300_map", "v300_map", "wspd300_kmh"} & keys)
    ):
        u300_r, v300_r = proj.project_wind(nh_fields["u300"], nh_fields["v300"], order=3)
        fields["u300_map"] = u300_r
        fields["v300_map"] = v300_r
        fields["wspd300_kmh"] = np.hypot(u300_r, v300_r).astype(np.float32) * 3.6

    if "u10hpa" in nh_fields and "v10hpa" in nh_fields and (
        keys is None or bool({"u10hpa", "v10hpa", "u10hpa_map", "v10hpa_map", "wspd10hpa_kmh"} & keys)
    ):
        u10h_r, v10h_r = proj.project_wind(nh_fields["u10hpa"], nh_fields["v10hpa"], order=3)
        fields["u10hpa_map"] = u10h_r
        fields["v10hpa_map"] = v10h_r
        fields["wspd10hpa_kmh"] = np.hypot(u10h_r, v10h_r).astype(np.float32) * 3.6

    if proj.view_name == POLAR_VIEW_NAME and ("u10hpa" in nh_fields or "t10_c" in nh_fields):
        ssw = compute_ssw_diagnostics_nh(nh_fields)
        if "u60_ms" in ssw:
            fields["_ssw_u60_ms"] = np.array(ssw["u60_ms"], dtype=np.float32)
        if "tcap_c" in ssw:
            fields["_ssw_tcap_c"] = np.array(ssw["tcap_c"], dtype=np.float32)

    return fields
