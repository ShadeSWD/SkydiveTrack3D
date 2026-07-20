"""
Fetch and stitch satellite imagery for a lat/lon bounding box.

Source: Esri "World Imagery" tiles (no API key required for personal use).
Tiles are cached on disk so a second view of the same area works offline.

Returns a numpy texture indexed [x, y, RGBA] (x=east, y=north) plus the
geographic extent, ready to drop onto the z=0 plane as a GLImageItem.
"""
import os
import math
import time
import tempfile
import urllib.request

import numpy as np
from PyQt5 import QtGui

TILE = 256
URL = ("https://server.arcgisonline.com/ArcGIS/rest/services/"
       "World_Imagery/MapServer/tile/{z}/{y}/{x}")
CACHE = os.path.join(tempfile.gettempdir(), "skydivetrack3d_tiles")
_HEADERS = {"User-Agent": "SkydiveTrack3D/1.0 (personal flight viewer)"}


def _deg2tile(lat, lon, z):
    n = 2 ** z
    x = (lon + 180.0) / 360.0 * n
    latr = math.radians(lat)
    y = (1.0 - math.asinh(math.tan(latr)) / math.pi) / 2.0 * n
    return x, y


def _tile2deg(x, y, z):
    n = 2 ** z
    lon = x / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n))))
    return lat, lon


def _pick_zoom(lat_min, lat_max, lon_min, lon_max, max_tiles=9, zmax=18):
    for z in range(zmax, 8, -1):
        x0, y0 = _deg2tile(lat_max, lon_min, z)
        x1, y1 = _deg2tile(lat_min, lon_max, z)
        tx = int(x1) - int(x0) + 1
        ty = int(y1) - int(y0) + 1
        if tx <= max_tiles and ty <= max_tiles:
            return z
    return 12


def _fetch_tile(z, x, y):
    os.makedirs(CACHE, exist_ok=True)
    fn = os.path.join(CACHE, f"{z}_{x}_{y}.jpg")
    if os.path.exists(fn) and os.path.getsize(fn) > 0:
        return fn
    url = URL.format(z=z, x=x, y=y)
    req = urllib.request.Request(url, headers=_HEADERS)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                data = r.read()
            with open(fn, "wb") as f:
                f.write(data)
            return fn
        except Exception:
            if attempt == 2:
                raise
            time.sleep(0.4)


def fetch_ground(lat_min, lat_max, lon_min, lon_max, margin=0.5, progress=None):
    """Return (texture[W,H,4] uint8, bounds) where bounds = dict with the
    lat/lon of the stitched image edges."""
    dlat = (lat_max - lat_min) or 1e-4
    dlon = (lon_max - lon_min) or 1e-4
    lat_min -= dlat * margin
    lat_max += dlat * margin
    lon_min -= dlon * margin
    lon_max += dlon * margin

    z = _pick_zoom(lat_min, lat_max, lon_min, lon_max)
    x0f, y0f = _deg2tile(lat_max, lon_min, z)   # top-left
    x1f, y1f = _deg2tile(lat_min, lon_max, z)   # bottom-right
    x0, y0 = int(math.floor(x0f)), int(math.floor(y0f))
    x1, y1 = int(math.floor(x1f)), int(math.floor(y1f))
    nx, ny = (x1 - x0 + 1), (y1 - y0 + 1)

    big = QtGui.QImage(nx * TILE, ny * TILE, QtGui.QImage.Format_RGBA8888)
    big.fill(QtGui.QColor(20, 22, 28))
    painter = QtGui.QPainter(big)
    total = nx * ny
    done = 0
    for ix in range(nx):
        for iy in range(ny):
            try:
                fn = _fetch_tile(z, x0 + ix, y0 + iy)
                img = QtGui.QImage(fn)
                if not img.isNull():
                    painter.drawImage(ix * TILE, iy * TILE, img)
            except Exception:
                pass
            done += 1
            if progress:
                progress(done, total)
    painter.end()

    # QImage -> numpy (H, W, 4)
    big = big.convertToFormat(QtGui.QImage.Format_RGBA8888)
    W, H = big.width(), big.height()
    ptr = big.constBits()
    ptr.setsize(H * W * 4)
    arr = np.frombuffer(ptr, np.uint8).reshape(H, W, 4)
    # -> texture indexed [x, y] with y increasing north (flip vertical)
    tex = np.transpose(arr, (1, 0, 2))[:, ::-1, :].copy()

    # geographic edges of the stitched image
    lat_top, lon_left = _tile2deg(x0, y0, z)
    lat_bot, lon_right = _tile2deg(x1 + 1, y1 + 1, z)
    bounds = dict(lat_top=lat_top, lat_bot=lat_bot,
                  lon_left=lon_left, lon_right=lon_right, zoom=z)
    return tex, bounds


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    import gpstrack, app as appmod
    s = gpstrack.parse_gpmf(gpstrack.extract_gpmd(sys.argv[1]))
    t = appmod.Track(s)
    lat = [x['lat'] for x in t.raw]; lon = [x['lon'] for x in t.raw]
    print("bbox", min(lat), max(lat), min(lon), max(lon))
    tex, b = fetch_ground(min(lat), max(lat), min(lon), max(lon),
                          progress=lambda d, tot: print(f"tile {d}/{tot}", end="\r"))
    print("\ntex", tex.shape, "zoom", b['zoom'])
    print("bounds", b)
    # save a preview
    out = os.path.join(tempfile.gettempdir(), "skydivetrack3d_sat_preview.png")
    prev = np.transpose(tex[:, ::-1, :], (1, 0, 2)).copy()  # back to (H,W,4)
    qi = QtGui.QImage(prev.data, prev.shape[1], prev.shape[0],
                      QtGui.QImage.Format_RGBA8888)
    qi.save(out)
    print("saved", out)
