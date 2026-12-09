"""WGS-84, ECEF and local ENU coordinate conversions."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
WGS84_B = WGS84_A * (1.0 - WGS84_F)


@dataclass(frozen=True)
class EnuFrame:
    """A local ENU frame fixed at a geodetic reference point."""

    latitude_deg: float
    longitude_deg: float
    height_m: float

    @property
    def origin_ecef(self) -> np.ndarray:
        return gps_to_ecef(self.latitude_deg, self.longitude_deg, self.height_m)

    @property
    def ecef_to_enu_rotation(self) -> np.ndarray:
        return ecef_to_enu_rotation(self.latitude_deg, self.longitude_deg)


def gps_to_ecef(latitude_deg: float, longitude_deg: float, height_m: float) -> np.ndarray:
    """Convert WGS-84 geodetic coordinates to ECEF metres."""

    latitude = math.radians(float(latitude_deg))
    longitude = math.radians(float(longitude_deg))
    sin_lat = math.sin(latitude)
    cos_lat = math.cos(latitude)
    radius = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    return np.array(
        [
            (radius + height_m) * cos_lat * math.cos(longitude),
            (radius + height_m) * cos_lat * math.sin(longitude),
            (radius * (1.0 - WGS84_E2) + height_m) * sin_lat,
        ],
        dtype=float,
    )


def ecef_to_gps(x_m: float, y_m: float, z_m: float) -> tuple[float, float, float]:
    """Convert ECEF metres to WGS-84 latitude, longitude and ellipsoid height.

    The iterative latitude update is stable at ordinary terrestrial locations and
    converges to sub-millimetre height precision in a few iterations.
    """

    x_m, y_m, z_m = float(x_m), float(y_m), float(z_m)
    longitude = math.atan2(y_m, x_m)
    p = math.hypot(x_m, y_m)
    if p < 1e-12:
        latitude = math.copysign(math.pi / 2.0, z_m)
        height = abs(z_m) - WGS84_B
        return math.degrees(latitude), math.degrees(longitude), height

    latitude = math.atan2(z_m, p * (1.0 - WGS84_E2))
    height = 0.0
    for _ in range(15):
        sin_lat = math.sin(latitude)
        radius = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
        cos_lat = math.cos(latitude)
        height = p / cos_lat - radius
        denominator = p * (1.0 - WGS84_E2 * radius / (radius + height))
        updated = math.atan2(z_m, denominator)
        if abs(updated - latitude) < 1e-14:
            latitude = updated
            break
        latitude = updated

    sin_lat = math.sin(latitude)
    radius = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    height = p / math.cos(latitude) - radius
    return math.degrees(latitude), math.degrees(longitude), height


def ecef_to_enu_rotation(latitude_ref_deg: float, longitude_ref_deg: float) -> np.ndarray:
    """Return the rotation that maps an ECEF displacement to East/North/Up."""

    latitude = math.radians(float(latitude_ref_deg))
    longitude = math.radians(float(longitude_ref_deg))
    sin_lat, cos_lat = math.sin(latitude), math.cos(latitude)
    sin_lon, cos_lon = math.sin(longitude), math.cos(longitude)
    return np.array(
        [
            [-sin_lon, cos_lon, 0.0],
            [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
            [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat],
        ],
        dtype=float,
    )


def ecef_to_enu(ecef: np.ndarray, frame: EnuFrame) -> np.ndarray:
    """Map one ECEF point or an array of points to a local ENU frame."""

    points = np.asarray(ecef, dtype=float)
    delta = points - frame.origin_ecef
    return delta @ frame.ecef_to_enu_rotation.T


def enu_to_ecef(enu: np.ndarray, frame: EnuFrame) -> np.ndarray:
    """Map one ENU point or an array of points back to ECEF."""

    points = np.asarray(enu, dtype=float)
    return points @ frame.ecef_to_enu_rotation + frame.origin_ecef

