"""gcs_map.py  -  street map under the flight map: position of this computer (Windows location service) and map tiles of OpenStreetMap.

The spawn point of the drone (origin of its local NED frame) is placed at the position of the computer. This changes only what the app draws: PX4, Gazebo and
the commands keep their local metres. Without a position or without internet the map shows the plain grid.
The position never leaves the computer as a number; the tile server only sees which map squares are asked for. Tiles and the last position are kept in
Logs/Ban_do (not under git).
"""
import json
import math
import queue
import subprocess
import threading
import time
import urllib.request

from PyQt5.QtCore import QPointF, QRect, QRectF
from PyQt5.QtGui import QImage, QPixmap

from gcs_config import LOG_DIR, read_json

# ============================== PARAMETERS ==============================
CACHE_DIR = LOG_DIR / "Ban_do"
PLACE_FILE = CACHE_DIR / "vi_tri.json"          # last position; "co_dinh": 1 = always use the lat, lon of this file
TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
USER_AGENT = "UAV-GroundStation/1.0"            # the tile server asks for a name of the program; nothing about the user or the project
ZOOM_MIN, ZOOM_MAX = 3, 19
PARENTS = 5                                     # a missing tile is drawn from a coarser one, at most this many levels up
CACHE_DAYS = 30
RETRY_S, NET_TIMEOUT_S, WORKERS = 20.0, 10.0, 2
TILES_IN_MEMORY = 400
LOCATE_TIMEOUT_S = 25
EARTH_R = 6378137.0
LOCATE_PS = """
Add-Type -AssemblyName System.Device
$w = New-Object System.Device.Location.GeoCoordinateWatcher([System.Device.Location.GeoPositionAccuracy]::High)
[void]$w.TryStart($true, [TimeSpan]::FromSeconds(5))
$t = [Diagnostics.Stopwatch]::StartNew()
while ($w.Position.Location.IsUnknown -and $w.Permission -ne 'Denied' -and $t.Elapsed.TotalSeconds -lt 15) { Start-Sleep -Milliseconds 200 }
$c = [Globalization.CultureInfo]::InvariantCulture
if (-not $w.Position.Location.IsUnknown) { $w.Position.Location.Latitude.ToString($c) + ' ' + $w.Position.Location.Longitude.ToString($c) }
"""
# ========================================================================


def device_location():
    """(latitude, longitude) of this computer from Windows, None when the location service is off or does not answer."""
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", LOCATE_PS], capture_output=True, text=True, timeout=LOCATE_TIMEOUT_S,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        lat, lon = (float(x) for x in r.stdout.split())
        return (lat, lon) if valid(lat, lon) else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def valid(lat, lon):
    return isinstance(lat, (int, float)) and isinstance(lon, (int, float)) and abs(lat) <= 85 and abs(lon) <= 180


class TileMap:
    """anchor = (lat, lon) of the local point x = y = 0. draw() is called by MapView; files and downloads are handled by threads."""

    def __init__(self):
        self.anchor, self.messages, self.failed = None, queue.Queue(), False
        self.pix, self.images, self.retry = {}, {}, {}
        self.pending, self.wanted, self.jobs, self.closed = set(), set(), queue.LifoQueue(), False

    def start(self):
        threading.Thread(target=self._locate, daemon=True).start()
        for _ in range(WORKERS):
            threading.Thread(target=self._work, daemon=True).start()

    def close(self):
        self.closed = True

    # ---------------------------------------------------------------- position
    def _locate(self):
        saved = read_json(PLACE_FILE)
        old = (saved.get("lat"), saved.get("lon"))
        old = old if valid(*old) else None
        if old and saved.get("co_dinh"):
            self.anchor = old
            return
        here = device_location()
        if here:
            self.anchor = here
            try:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                PLACE_FILE.write_text(json.dumps({"lat": here[0], "lon": here[1], "co_dinh": 0}, indent=2), encoding="utf-8")
            except OSError:
                pass
        elif old:
            self.anchor = old
            self.messages.put("Windows không trả lời vị trí, bản đồ dùng vị trí của lần mở trước.")
        else:
            self.messages.put("Chưa lấy được vị trí của máy, bản đồ hiện lưới. Bật Settings > Privacy & security > Location rồi mở lại app.")

    # ---------------------------------------------------------------- tiles
    def _work(self):
        while not self.closed:
            try:
                key = self.jobs.get(timeout=0.5)
            except queue.Empty:
                continue
            if key in self.wanted:                          # the map may have moved on while this tile was waiting
                img = self._load(key)
                if img is None:
                    self.retry[key] = time.monotonic() + RETRY_S
                else:
                    self.images[key] = img
            self.pending.discard(key)

    def _load(self, key):
        f = CACHE_DIR.joinpath(*map(str, key)).with_suffix(".png")
        try:
            fresh = time.time() - f.stat().st_mtime < CACHE_DAYS * 86400
        except OSError:
            fresh = False
        if not fresh:
            try:
                req = urllib.request.Request(TILE_URL.format(z=key[0], x=key[1], y=key[2]), headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=NET_TIMEOUT_S) as r:
                    data = r.read()
                if not QImage.fromData(data).isNull():
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_bytes(data)
                self.failed = False
            except (OSError, ValueError):                   # no internet: an old file is better than nothing
                self.failed = True
        img = QImage(str(f))
        return None if img.isNull() else img

    def tile(self, key):
        """Picture of one tile, or None while it is being fetched."""
        if key in self.images:
            if len(self.pix) >= TILES_IN_MEMORY:
                self.pix.clear()
            self.pix[key] = QPixmap.fromImage(self.images.pop(key))
        p = self.pix.get(key)
        if p is None and key not in self.pending and time.monotonic() >= self.retry.get(key, 0.0):
            self.pending.add(key)
            self.jobs.put(key)
        return p

    # ---------------------------------------------------------------- geometry
    def _scale(self, z):
        """Tiles per local metre (the map projection stretches lengths by 1 / cos(latitude)) and tile coordinates of the anchor."""
        lat, lon, n = math.radians(self.anchor[0]), self.anchor[1], 2 ** z
        return n / (2 * math.pi * EARTH_R * math.cos(lat)), (lon + 180) / 360 * n, (1 - math.asinh(math.tan(lat)) / math.pi) / 2 * n

    def draw(self, g, view):
        """Paints the tiles below the view; False when there is nothing to show."""
        if self.anchor is None:
            return False
        z = math.log2(view.ppm * 2 * math.pi * EARTH_R * math.cos(math.radians(self.anchor[0])) / 256)
        z = min(max(round(z), ZOOM_MIN), ZOOM_MAX)
        k, tx, ty = self._scale(z)
        (north, west), (south, east) = view.to_m(QPointF(0, 0)), view.to_m(QPointF(view.width(), view.height()))
        cols = range(math.floor(tx + west * k), math.floor(tx + east * k) + 1)
        rows = range(max(math.floor(ty - north * k), 0), min(math.floor(ty - south * k), 2 ** z - 1) + 1)
        self.wanted = {(z, c % 2 ** z, r) for c in cols for r in rows}
        g.save()
        g.setRenderHint(g.SmoothPixmapTransform)
        for c in cols:
            for r in rows:
                a, b = view.to_px((ty - r) / k, (c - tx) / k).toPoint(), view.to_px((ty - r - 1) / k, (c + 1 - tx) / k).toPoint()
                box, cc = QRect(a.x(), a.y(), b.x() - a.x(), b.y() - a.y()), c % 2 ** z
                p = self.tile((z, cc, r))
                if p is not None:
                    g.drawPixmap(box, p)
                    continue
                for up in range(1, PARENTS + 1):
                    p = self.pix.get((z - up, cc >> up, r >> up))
                    if p is not None:
                        s = 256 / 2 ** up
                        g.drawPixmap(QRectF(box), p, QRectF((cc % 2 ** up) * s, (r % 2 ** up) * s, s, s))
                        break
        g.restore()
        return True
