"""
SkydiveTrack 3D — open a GoPro .MP4, extract its GPS track, and view the whole
flight in an interactive 3D scene (rotate/zoom with the mouse).

Features
  * shows the entire track recorded in the video
  * auto-detected flight phases, colour-coded:
        gray   – in the aircraft (climb) / standing on the ground
        orange – freefall / wingsuit
        cyan   – under canopy
  * per-second tick markers (labels every 5 s)
  * exit / deployment / landing markers
  * optional satellite-imagery ground layer (Esri World Imagery)
  * flight stats + phase legend

Pure-Python GPS extraction (gpstrack.py) — no ffmpeg — packages into a single
portable .exe.
"""
import os
import sys
import math

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from OpenGL.GL import GL_DEPTH_TEST, GL_BLEND

import gpstrack
import tiles

APP_NAME = "SkydiveTrack 3D"

# ---- track cleaning ---------------------------------------------------------
DEFAULT_DOP = 20.0
MIN_FIX = 3
MAX_SPEED = 160.0          # m/s gate for GPS-garbage segmentation

# ---- phase detection --------------------------------------------------------
GND_AGL = 25.0             # m above landing elevation still counts as "ground"
GND_SPD = 3.5              # m/s horizontal ground speed threshold
FF_EXIT = -9.0             # descent slower (less negative) than this => canopy
HOLD = 2.0                 # s the descent must stay shallow to call it "open"

# phase codes
GROUND, PLANE, FREEFALL, CANOPY = 0, 1, 2, 3
PHASE_NAME = {GROUND: "Ground", PLANE: "Aircraft", FREEFALL: "Freefall / wing",
              CANOPY: "Canopy"}
PHASE_COL = {
    GROUND:   (0.55, 0.57, 0.62, 1.0),
    PLANE:    (0.70, 0.74, 0.82, 1.0),
    FREEFALL: (1.00, 0.50, 0.12, 1.0),
    CANOPY:   (0.15, 0.75, 1.00, 1.0),
}
PHASE_HEX = {k: "#%02x%02x%02x" % (int(c[0] * 255), int(c[1] * 255), int(c[2] * 255))
             for k, c in PHASE_COL.items()}


def _haversine(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def _smooth(y, t, win_s):
    """Moving-average smoothing of y(t) over a ~win_s time window."""
    if len(y) < 3:
        return np.asarray(y, float)
    dt = np.median(np.diff(t)) or 0.1
    w = max(1, int(round(win_s / dt)))
    if w < 2:
        return np.asarray(y, float)
    k = np.ones(w) / w
    return np.convolve(np.asarray(y, float), k, mode='same')


class Track:
    """Cleaned flight track in local ENU metres, with detected phases."""

    def __init__(self, samples, dop_max=DEFAULT_DOP):
        fixed = [s for s in samples if s['fix'] >= MIN_FIX and s['t'] is not None]
        if not fixed:
            fixed = [s for s in samples if s['fix'] >= 2 and s['t'] is not None]
        if not fixed:
            raise ValueError("No GPS fix in this file — the camera hadn't "
                             "locked onto satellites while recording.")
        good = [s for s in fixed if (s['dop'] is None or s['dop'] <= dop_max)]
        if not good:
            good = fixed
        good.sort(key=lambda s: s['t'])
        dedup = []
        for s in good:
            if dedup and abs(s['t'] - dedup[-1]['t']) < 1e-4:
                continue
            dedup.append(s)
        # drop wild altitude spikes (GoPro GPS sometimes emits -600 m etc):
        # reject a point whose altitude is far from the local median
        alts = [s['alt'] for s in dedup]
        keep = []
        for i, s in enumerate(dedup):
            lo = max(0, i - 5); hi = min(len(alts), i + 6)
            med = sorted(alts[lo:hi])[(hi - lo) // 2]
            if -300.0 <= s['alt'] <= 12000.0 and abs(s['alt'] - med) < 400.0:
                keep.append(s)
        dedup = keep or dedup
        # split on physically impossible horizontal jumps (GPS garbage)
        segments, cur = [], []
        for s in dedup:
            if cur:
                dt = s['t'] - cur[-1]['t']
                d = _haversine(cur[-1]['lat'], cur[-1]['lon'], s['lat'], s['lon'])
                if dt <= 0 or d / dt > MAX_SPEED:
                    segments.append(cur)
                    cur = []
            cur.append(s)
        if cur:
            segments.append(cur)
        # keep the segment with the most points — the main recorded track
        # (robust against short garbage bursts that inflate altitude range)
        seg = max(segments, key=len)
        self.raw = seg
        self.n = len(seg)
        if self.n < 2:
            raise ValueError("track too short after cleaning")

        self.lat0 = sum(s['lat'] for s in seg) / self.n
        self.lon0 = sum(s['lon'] for s in seg) / self.n
        self.mlat = 111132.0
        self.mlon = 111320.0 * math.cos(math.radians(self.lat0))
        alt_min = min(s['alt'] for s in seg)
        self.t = np.array([s['t'] for s in seg]); self.t -= self.t[0]
        self.east = np.array([(s['lon'] - self.lon0) * self.mlon for s in seg])
        self.north = np.array([(s['lat'] - self.lat0) * self.mlat for s in seg])
        self.up = np.array([s['alt'] - alt_min for s in seg])
        self.alt = np.array([s['alt'] for s in seg])
        self.sp2d = np.array([s['sp2d'] for s in seg])
        self.sp3d = np.array([s['sp3d'] for s in seg])
        self.pts = np.column_stack([self.east, self.north, self.up])

        self._detect_phases()

    def enu(self, lat, lon):
        return (lon - self.lon0) * self.mlon, (lat - self.lat0) * self.mlat

    # --- phase detection ---
    def _detect_phases(self):
        n = self.n
        ground_alt = float(np.percentile(self.alt, 2))
        self.agl = self.alt - ground_alt
        vz = _smooth(np.gradient(self.alt, self.t), self.t, 1.2)  # m/s (+up)
        vh = np.where(self.sp2d > 0, self.sp2d,
                      _smooth(np.hypot(np.gradient(self.east, self.t),
                                       np.gradient(self.north, self.t)), self.t, 1.2))
        self.vz, self.vh = vz, vh

        # GoPro GPS altitude is often unreliable (frozen / flat). If there is
        # too little vertical range, don't invent phases — show the horizontal
        # track coloured by whether it's moving fast (wing) or slow.
        self.alt_ok = float(np.ptp(self.alt)) > 80.0
        self.apex = int(np.argmax(self.alt))
        self.opening = None
        self.landing = None
        self.has_ff = False
        if not self.alt_ok:
            fast = _smooth(self.sp3d, self.t, 4.0) > 18.0
            self.phase = np.where(fast, FREEFALL, CANOPY)
            return

        apex = self.apex
        phase = np.zeros(n, dtype=int)

        # ascent: ground (standing) or aircraft
        for i in range(0, apex + 1):
            if self.agl[i] < GND_AGL and vh[i] < GND_SPD:
                phase[i] = GROUND
            else:
                phase[i] = PLANE

        # descent: find canopy deployment (descent stays shallow for HOLD sec)
        opening = n
        i = apex + 1
        while i < n:
            if vz[i] > FF_EXIT:
                j = i
                while j < n and self.t[j] - self.t[i] < HOLD:
                    j += 1
                if np.all(vz[i:j] > FF_EXIT):
                    opening = i
                    break
            i += 1
        # is there a REAL freefall/wing in the GPS? GoPro often loses lock in
        # the plane + high-speed freefall and only reacquires under canopy, so
        # the apex is just where GPS came back, not the exit. Decide on
        # SUSTAINED speed (2.5 s window), not a momentary reacquisition spike:
        #   belly freefall -> sustained sink > 22 m/s
        #   wingsuit       -> sustained horizontal > 28 m/s with real descent
        vz_s = _smooth(np.gradient(self.alt, self.t), self.t, 4.0)
        sp3d_s = _smooth(self.sp3d, self.t, 4.0)
        d = slice(apex, n)
        sink_sus = float(-np.min(vz_s[d])) if vz_s[d].size else 0.0
        v3d_sus = float(np.max(sp3d_s[d])) if sp3d_s[d].size else 0.0
        # canopy tops out ~20-25 m/s 3D; wingsuit/freefall sustain 35-60 m/s.
        # (a slow GPS-settling sink right after re-acquisition must NOT count,
        #  so key off sustained 3D speed, not the vertical rate)
        self.has_ff = v3d_sus > 33.0
        if not self.has_ff:
            opening = apex + 1   # no real freefall captured -> all canopy

        for i in range(apex + 1, min(opening, n)):
            phase[i] = FREEFALL
        for i in range(opening, n):
            phase[i] = CANOPY

        # trailing ground (after landing)
        land = None
        for i in range(n - 1, apex, -1):
            if self.agl[i] < GND_AGL and vh[i] < GND_SPD and abs(vz[i]) < 1.5:
                land = i
            else:
                break
        if land is not None:
            phase[land:] = GROUND

        self.phase = phase
        self.apex = apex
        self.opening = opening if opening < n else None
        self.landing = land

    def phase_runs(self):
        """Contiguous (phase, i0, i1) runs; runs overlap by 1 pt so lines join."""
        runs = []
        start = 0
        for i in range(1, self.n):
            if self.phase[i] != self.phase[start]:
                runs.append((self.phase[start], start, i))   # i exclusive+join
                start = i
        runs.append((self.phase[start], start, self.n))
        return runs

    def second_marks(self):
        """Seconds counted FROM the exit/top (0 s) DOWN to landing (max).

        When altitude is usable, t=0 is the highest point (exit / where the
        canopy GPS starts) and the count stops at touchdown, so the numbers
        grow as the flyer descends. For flat tracks (unreliable altitude) we
        count from the start of the recorded track."""
        if self.alt_ok:
            i_start = self.apex
            i_end = self.landing if self.landing else self.n - 1
        else:
            i_start, i_end = 0, self.n - 1
        if i_end <= i_start:
            i_start, i_end = 0, self.n - 1
        t0 = self.t[i_start]
        marks = []
        tmax = int(math.floor(self.t[i_end] - t0))
        j = i_start
        for sec in range(0, tmax + 1):
            while j + 1 <= i_end and abs(self.t[j + 1] - t0 - sec) < abs(self.t[j] - t0 - sec):
                j += 1
            marks.append((sec, j))
        return marks

    # --- stats ---
    def stats(self):
        dur = float(self.t[-1] - self.t[0])
        drop = float(self.alt.max() - self.alt.min())
        dist2d = float(np.sum(np.hypot(np.diff(self.east), np.diff(self.north))))
        out = dict(duration=dur, drop=drop, dist2d=dist2d,
                   alt_top=float(self.alt.max()), alt_bot=float(self.alt.min()),
                   vmax=float(self.sp3d.max()) if self.n else 0)
        # per-phase
        ph = {}
        for code in (PLANE, FREEFALL, CANOPY, GROUND):
            mask = self.phase == code
            if not mask.any():
                continue
            tt = self.t[mask]
            d = dict(dur=float(tt.max() - tt.min()) if mask.sum() > 1 else 0.0,
                     vspeed=float(-np.mean(self.vz[mask])))
            if code == FREEFALL or code == CANOPY:
                idx = np.where(mask)[0]
                e = self.east[idx]; nrt = self.north[idx]
                horiz = float(np.sum(np.hypot(np.diff(e), np.diff(nrt))))
                vdrop = float(self.alt[idx].max() - self.alt[idx].min())
                d['horiz'] = horiz
                d['glide'] = horiz / vdrop if vdrop > 1 else 0.0
                d['hspeed_max'] = float(self.sp2d[idx].max())
            ph[code] = d
        out['phases'] = ph
        out['exit_agl'] = float(self.agl[self.apex])
        out['open_agl'] = float(self.agl[self.opening]) if self.opening else None
        return out

    # --- export ---
    def to_gpx(self):
        import datetime
        rows = []
        for s in self.raw:
            iso = datetime.datetime.fromtimestamp(
                s['t'], datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
            rows.append(f'  <trkpt lat="{s["lat"]:.7f}" lon="{s["lon"]:.7f}">'
                        f'<ele>{s["alt"]:.1f}</ele><time>{iso}</time></trkpt>')
        return ('<?xml version="1.0" encoding="UTF-8"?>\n'
                '<gpx version="1.1" creator="SkydiveTrack3D" '
                'xmlns="http://www.topografix.com/GPX/1/1">\n'
                '<trk><name>flight</name><trkseg>\n'
                + '\n'.join(rows) + '\n</trkseg></trk></gpx>\n')

    def to_kml(self):
        coords = ' '.join(f'{s["lon"]:.7f},{s["lat"]:.7f},{s["alt"]:.1f}'
                          for s in self.raw)
        return ('<?xml version="1.0" encoding="UTF-8"?>\n'
                '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>\n'
                '<Placemark><name>flight</name>'
                '<Style><LineStyle><color>ff00aaff</color><width>3</width>'
                '</LineStyle></Style>\n'
                '<LineString><extrude>0</extrude><tessellate>1</tessellate>'
                '<altitudeMode>absolute</altitudeMode>\n'
                f'<coordinates>{coords}</coordinates>\n'
                '</LineString></Placemark>\n</Document></kml>\n')


# ---------------------------------------------------------------------------
# Background workers
# ---------------------------------------------------------------------------
class Worker(QtCore.QThread):
    done = QtCore.pyqtSignal(object, str)
    progress = QtCore.pyqtSignal(str)

    def __init__(self, path, dop_max):
        super().__init__()
        self.path, self.dop_max = path, dop_max

    def run(self):
        try:
            self.progress.emit("Reading metadata stream…")
            data = gpstrack.extract_gpmd(self.path)
            self.progress.emit("Parsing GPS…")
            samples = gpstrack.parse_gpmf(data)
            if not samples:
                self.done.emit(None, "No GPS data found in this file.")
                return
            self.progress.emit("Detecting phases…")
            self.done.emit(Track(samples, self.dop_max), "")
        except Exception as e:
            self.done.emit(None, str(e))


class SatWorker(QtCore.QThread):
    done = QtCore.pyqtSignal(object, object, str)   # tex, bounds, error
    progress = QtCore.pyqtSignal(int, int)

    def __init__(self, bbox):
        super().__init__()
        self.bbox = bbox

    def run(self):
        try:
            latmn, latmx, lonmn, lonmx = self.bbox
            tex, b = tiles.fetch_ground(
                latmn, latmx, lonmn, lonmx,
                progress=lambda d, t: self.progress.emit(d, t))
            self.done.emit(tex, b, "")
        except Exception as e:
            self.done.emit(None, None, str(e))


# ---------------------------------------------------------------------------
# 3D view
# ---------------------------------------------------------------------------
class View3D(gl.GLViewWidget):
    def __init__(self):
        super().__init__()
        self.setBackgroundColor(pg.mkColor(12, 14, 20))
        self.dyn = []
        self.grid = None
        self.sat = None
        self.track = None

    def _add(self, it):
        self.addItem(it); self.dyn.append(it)

    def clear_dynamic(self):
        for it in self.dyn:
            self.removeItem(it)
        self.dyn = []

    def show_track(self, track: Track):
        self.clear_dynamic()
        self.track = track
        pts = track.pts.astype(np.float32)
        span = max(float(np.ptp(track.east)), float(np.ptp(track.north)),
                   float(np.ptp(track.up)), 1.0)
        cx, cy = float(track.east.mean()), float(track.north.mean())

        # reference grid (hidden once satellite is shown)
        if self.grid is not None:
            self.removeItem(self.grid); self.grid = None
        g = gl.GLGridItem()
        step = _nice_step(span)
        g.setSpacing(step, step, step)
        gsize = math.ceil(span / step) * step * 1.8
        g.setSize(gsize, gsize, 1)
        g.translate(cx, cy, 0)
        g.setColor(pg.mkColor(60, 66, 80, 110))
        self.addItem(g); self.grid = g
        if self.sat is not None:
            self.removeItem(self.sat); self.sat = None

        # ground shadow of the path
        shadow = pts.copy(); shadow[:, 2] = 0
        self._add(gl.GLLinePlotItem(pos=shadow, color=(0.35, 0.38, 0.44, 0.5),
                                    width=1.0, antialias=True, mode='line_strip'))

        # coloured track, one line item per phase run.
        # aircraft/no-GPS runs are drawn thin & translucent (interpolated)
        for code, i0, i1 in track.phase_runs():
            seg = pts[i0:i1]
            if len(seg) < 2:
                continue
            if code == PLANE:
                col = PHASE_COL[PLANE][:3] + (0.55,)
                self._add(gl.GLLinePlotItem(pos=seg, color=col, width=1.5,
                                            antialias=True, mode='line_strip'))
            else:
                self._add(gl.GLLinePlotItem(pos=seg, color=PHASE_COL[code],
                                            width=3.0, antialias=True,
                                            mode='line_strip'))

        # per-second ticks (dot each second) + spaced-out second labels so they
        # don't pile up where the canopy spiral bunches near the ground
        marks = track.second_marks()
        mpts = np.array([pts[j] for _s, j in marks], dtype=np.float32)
        if len(mpts):
            self._add(gl.GLScatterPlotItem(pos=mpts, size=5.0,
                                           color=(1, 1, 1, 0.85), pxMode=True))
            min_gap = span * 0.05
            last = None
            for sec, j in marks:
                if sec % 5 != 0:
                    continue
                p = pts[j]
                if last is not None and np.linalg.norm(p - last) < min_gap:
                    continue
                self._add(gl.GLTextItem(pos=p, text=f"{sec}s",
                                        color=(210, 216, 228, 255)))
                last = p

        # phase-boundary markers (only meaningful when altitude is usable)
        if track.alt_ok:
            if track.has_ff:
                self._marker(pts[track.apex], (1.0, 0.1, 0.9, 1), 15,
                             f"EXIT {track.agl[track.apex]:.0f} m")
                if track.opening:
                    self._marker(pts[track.opening], (1.0, 0.9, 0.1, 1), 13,
                                 f"OPEN {track.agl[track.opening]:.0f} m")
            else:
                # GPS reacquired here (already under canopy); not the real exit
                self._marker(pts[track.apex], (0.85, 0.9, 1.0, 1), 13,
                             f"GPS top {track.alt[track.apex]:.0f} m")
            if track.landing:
                self._marker(pts[track.landing], (1, 1, 1, 1), 12, "LAND")

        midx = float((track.east.max() + track.east.min()) / 2)
        midy = float((track.north.max() + track.north.min()) / 2)
        midz = float((track.up.max() + track.up.min()) / 2)
        diag = math.sqrt(float(np.ptp(track.east)) ** 2 +
                         float(np.ptp(track.north)) ** 2 +
                         float(np.ptp(track.up)) ** 2)
        self.opts['center'] = pg.Vector(midx, midy, midz)
        self.setCameraPosition(distance=max(diag * 1.15, 200),
                               elevation=20, azimuth=-60)

    def _marker(self, p, color, size, label):
        self._add(gl.GLScatterPlotItem(pos=np.array([p], dtype=np.float32),
                                       size=size, color=color, pxMode=True))
        self._add(gl.GLTextItem(pos=p, text="  " + label,
                                color=tuple(int(c * 255) for c in color[:3]) + (255,)))

    def set_satellite(self, tex, bounds, show=True):
        if self.sat is not None:
            self.removeItem(self.sat); self.sat = None
        if not show or self.track is None:
            if self.grid is not None:
                self.grid.setVisible(True)
            return
        tr = self.track
        el = (bounds['lon_left'] - tr.lon0) * tr.mlon
        er = (bounds['lon_right'] - tr.lon0) * tr.mlon
        nt = (bounds['lat_top'] - tr.lat0) * tr.mlat
        nb = (bounds['lat_bot'] - tr.lat0) * tr.mlat
        W, H = tex.shape[0], tex.shape[1]
        img = gl.GLImageItem(tex)
        # draw with depth-test OFF and first (lowest depth value) so the imagery
        # is ALWAYS a background layer and never occludes the track, at any
        # viewing angle (even rotating to look from below)
        img.setGLOptions({GL_DEPTH_TEST: False, GL_BLEND: False})
        img.scale((er - el) / W, (nt - nb) / H, 1.0)
        img.translate(el, nb, -2.0)
        img.setDepthValue(-100000)
        self.addItem(img); self.sat = img
        if self.grid is not None:
            self.grid.setVisible(False)


def _nice_step(span):
    raw = span / 8.0
    mag = 10 ** math.floor(math.log10(raw)) if raw > 0 else 1
    for m in (1, 2, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------
class Main(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1220, 820)
        self.setAcceptDrops(True)
        self.worker = None
        self.satworker = None
        self.track = None

        self.view = View3D()

        tb = self.addToolBar("main")
        tb.setMovable(False)
        a_open = QtWidgets.QAction("📂  Open GoPro file…", self)
        a_open.triggered.connect(self.pick_file)
        tb.addAction(a_open)
        tb.addSeparator()
        self.satChk = QtWidgets.QCheckBox("🛰 Satellite ground")
        self.satChk.setChecked(True)
        self.satChk.stateChanged.connect(self.toggle_sat)
        tb.addWidget(self.satChk)
        tb.addSeparator()
        self.topAct = QtWidgets.QAction("⬇ Top view", self)
        self.topAct.setCheckable(True)
        self.topAct.setToolTip("Look straight down (2D plan over the map)")
        self.topAct.triggered.connect(self.toggle_top)
        tb.addAction(self.topAct)
        self.expAct = QtWidgets.QAction("💾 Export GPX/KML", self)
        self.expAct.triggered.connect(self.export_track)
        tb.addAction(self.expAct)
        tb.addSeparator()
        tb.addWidget(QtWidgets.QLabel("  Max DOP "))
        self.dopBox = QtWidgets.QDoubleSpinBox()
        self.dopBox.setRange(1.0, 99.0); self.dopBox.setValue(DEFAULT_DOP)
        self.dopBox.setSingleStep(1.0)
        tb.addWidget(self.dopBox)

        self.info = QtWidgets.QLabel(self.view)
        self.info.setTextFormat(QtCore.Qt.RichText)
        self.info.setStyleSheet(
            "color:#e6ebf5; background:rgba(18,22,30,190);"
            "padding:10px 13px; border-radius:9px;"
            "font-family:Consolas,monospace; font-size:12px;")
        self.info.move(14, 14)
        self.info.setText("Open a GoPro .MP4 to load a flight.<br>"
                          "Drag &amp; drop a file here, or use the button above.")
        self.info.adjustSize()

        self.status = self.statusBar()
        central = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.view)
        self.setCentralWidget(central)

    def pick_file(self):
        start = "E:\\DCIM\\100GOPRO" if os.path.isdir("E:\\DCIM\\100GOPRO") else ""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open GoPro video", start, "GoPro video (*.mp4 *.MP4 *.360)")
        if path:
            self.load(path)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for url in e.mimeData().urls():
            p = url.toLocalFile()
            if p:
                self.load(p); break

    def load(self, path):
        if self.worker and self.worker.isRunning():
            return
        self._sat_tex = None; self._sat_bounds = None
        self.current_path = path
        self.setWindowTitle(f"{APP_NAME} — {os.path.basename(path)}")
        self.status.showMessage("Loading…")
        self.info.setText(f"Loading {os.path.basename(path)} …")
        self.info.adjustSize()
        self.worker = Worker(path, self.dopBox.value())
        self.worker.progress.connect(self.status.showMessage)
        self.worker.done.connect(self.on_loaded)
        self.worker.start()

    def on_loaded(self, track, err):
        if track is None:
            self.status.showMessage("Failed")
            QtWidgets.QMessageBox.warning(self, APP_NAME, err or "Could not load track.")
            self.info.setText(f"⚠  {err}")
            self.info.adjustSize()
            return
        self.track = track
        self.view.show_track(track)
        self.info.setText(self._stats_html(track))
        self.info.adjustSize()
        self.status.showMessage("Loaded")
        if self.satChk.isChecked():
            self.start_sat(track)

    def _stats_html(self, track):
        s = track.stats()
        def row(code):
            p = s['phases'].get(code)
            if not p:
                return ""
            extra = ""
            if 'glide' in p and p['glide']:
                extra = (f" · {p['hspeed_max']*3.6:.0f} km/h · "
                         f"glide {p['glide']:.2f}")
            return (f"<span style='color:{PHASE_HEX[code]}'>■</span> "
                    f"{PHASE_NAME[code]}: {p['dur']:.0f} s · "
                    f"↓{p['vspeed']:.0f} m/s{extra}<br>")
        html = (
            f"<b>{s['duration']:.0f} s</b> &nbsp; {track.n} GPS pts &nbsp; "
            f"alt {s['alt_top']:.0f}→{s['alt_bot']:.0f} m "
            f"(drop {s['drop']:.0f})<br>"
            f"horizontal {s['dist2d']/1000:.2f} km &nbsp; "
            f"vmax {s['vmax']*3.6:.0f} km/h<br>")
        if not track.alt_ok:
            html += ("<span style='color:#f0c060'>⚠ GPS altitude unreliable "
                     "(frozen/flat) — showing horizontal track only</span>")
        elif track.has_ff:
            html += f"exit {s['exit_agl']:.0f} m AGL"
            if s['open_agl']:
                html += f" &nbsp; deploy {s['open_agl']:.0f} m AGL"
        else:
            html += (f"<span style='color:#f0c060'>GPS top {s['alt_top']:.0f} m — "
                     f"freefall / aircraft above not in GPS (lock lost)</span>")
        html += "<br><br>"
        for code in (PLANE, FREEFALL, CANOPY, GROUND):
            html += row(code)
        html += ("<span style='color:#98a0b0'>drag: rotate · scroll: zoom · "
                 "shift-drag: pan</span>")
        return html

    # --- satellite ---
    def start_sat(self, track):
        if self.satworker and self.satworker.isRunning():
            return
        bbox = (float(min(s['lat'] for s in track.raw)),
                float(max(s['lat'] for s in track.raw)),
                float(min(s['lon'] for s in track.raw)),
                float(max(s['lon'] for s in track.raw)))
        self.status.showMessage("Fetching satellite imagery…")
        self.satworker = SatWorker(bbox)
        self.satworker.progress.connect(
            lambda d, t: self.status.showMessage(f"Satellite tiles {d}/{t}…"))
        self.satworker.done.connect(self.on_sat)
        self.satworker.start()

    def on_sat(self, tex, bounds, err):
        if tex is None:
            self.status.showMessage(f"Satellite unavailable ({err}); showing grid")
            return
        self._sat_tex, self._sat_bounds = tex, bounds
        self.view.set_satellite(tex, bounds, show=self.satChk.isChecked())
        self.status.showMessage("Loaded")

    def toggle_sat(self):
        if self.track is None:
            return
        if self.satChk.isChecked():
            if getattr(self, "_sat_tex", None) is not None:
                self.view.set_satellite(self._sat_tex, self._sat_bounds, show=True)
            else:
                self.start_sat(self.track)
        else:
            self.view.set_satellite(None, None, show=False)

    def toggle_top(self):
        if self.topAct.isChecked():
            self.view.setCameraPosition(elevation=89.9, azimuth=-90)
        else:
            self.view.setCameraPosition(elevation=20, azimuth=-60)

    def export_track(self):
        if self.track is None:
            QtWidgets.QMessageBox.information(self, APP_NAME, "Load a flight first.")
            return
        base = os.path.splitext(os.path.basename(
            getattr(self, "current_path", "flight")))[0] or "flight"
        start = os.path.join(os.path.expanduser("~"), base)
        path, flt = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export track", start, "GPX (*.gpx);;KML (*.kml)")
        if not path:
            return
        try:
            is_kml = path.lower().endswith(".kml") or "kml" in flt.lower()
            if is_kml and not path.lower().endswith(".kml"):
                path += ".kml"
            if not is_kml and not path.lower().endswith(".gpx"):
                path += ".gpx"
            data = self.track.to_kml() if is_kml else self.track.to_gpx()
            with open(path, "w", encoding="utf-8") as f:
                f.write(data)
            self.status.showMessage(f"Saved {os.path.basename(path)}")
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, APP_NAME, f"Export failed: {e}")

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.info.move(14, 14)


def _install_crashlog():
    import traceback, tempfile
    logp = os.path.join(tempfile.gettempdir(), "skydivetrack3d_crash.log")

    def hook(exc_type, exc, tb):
        try:
            with open(logp, "w", encoding="utf-8") as f:
                traceback.print_exception(exc_type, exc, tb, file=f)
        except Exception:
            pass
        sys.__excepthook__(exc_type, exc, tb)
    sys.excepthook = hook


def main():
    _install_crashlog()
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    w = Main()
    w.show()
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        QtCore.QTimer.singleShot(200, lambda: w.load(sys.argv[1]))
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
