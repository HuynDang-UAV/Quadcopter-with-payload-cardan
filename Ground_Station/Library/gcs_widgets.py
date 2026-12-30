"""gcs_widgets.py  -  widgets of the ground station in the style of QGroundControl: map with waypoints, 3-D view, attitude and compass, sticks, slide-to-confirm bar,
strip chart, torque bars, hook-offset view."""
import math
from collections import deque

import numpy as np
from PyQt5.QtCore import QPoint, QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PyQt5.QtWidgets import (QButtonGroup, QCheckBox, QDoubleSpinBox, QFormLayout, QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QToolButton, QVBoxLayout,
                             QWidget)

import gcs_core as core

# ============================== PARAMETERS ==============================
# colours of the dark theme; LIGHT below holds the values that differ in the light one
C_BG, C_PANEL, C_INK, C_INK2, C_GRID, C_GRID_MAJOR = "#1c1c1c", "#262626", "#f2f2f2", "#b0b0b0", "#343434", "#4c4c4c"
C_MAP, C_MAP_GRID, C_MAP_MAJOR = "#2b3430", "#354039", "#46544b"
C_BUTTON, C_HOVER, C_YELLOW = "#4a4a50", "#62626e", "#fff291"  # button, button under the mouse, selected item (colours of QGroundControl)
C_TCN, C_REF = "#3f8fee", "#f07c3e"                         # TCN / reference (joint sensor or SMC): fixed colours in every view
C_PATH, C_TRAIL, C_WP = "#fff291", "#d8d8d8", "#2fa84f"
C_OK, C_WARN, C_BAD = "#2fa84f", "#d98200", "#d8323f"         # filled areas and dots, same in both themes
C_OK_TEXT, C_WARN_TEXT, C_BAD_TEXT = "#5fd47c", "#ffb13d", "#ff7b85"
C_FIELD, C_FIELD_OFF, C_OFF, C_OFF_INK = "#3a3a3f", "#2a2a2c", "#333336", "#7c7c7c"     # input box, disabled input box, disabled button and its text
C_PAD, C_OVERLAY, C_TOAST = "#000000", "rgba(20,20,20,190)", "rgba(20,20,20,215)"       # stick, telemetry box, message box
C_SELECTED_INK = "#1c1c1c"                                  # text on a selected (yellow) button and on the white knob, same in both themes
LIGHT = dict(C_BG="#eef0f2", C_PANEL="#ffffff", C_INK="#1b1d20", C_INK2="#5a5f66", C_GRID="#e8eaec", C_GRID_MAJOR="#c3c8cd",
             C_MAP="#fbfcfc", C_MAP_GRID="#eaedef", C_MAP_MAJOR="#d0d5d9", C_BUTTON="#e2e5e9", C_HOVER="#cfd4da", C_YELLOW="#ffd84d",
             C_TCN="#1f6fd0", C_REF="#d9601a", C_PATH="#a3199c", C_TRAIL="#666b72", C_OK_TEXT="#1d7a3a", C_WARN_TEXT="#965800", C_BAD_TEXT="#b3202c",
             C_FIELD="#ffffff", C_FIELD_OFF="#eceef0", C_OFF="#f0f1f3", C_OFF_INK="#9aa0a6", C_PAD="#ffffff", C_OVERLAY="rgba(255,255,255,225)",
             C_TOAST="rgba(255,255,255,240)")
DARK = {k: globals()[k] for k in LIGHT}
FONT, ICON_FONT = "Segoe UI", "Segoe MDL2 Assets"
MAP_PX_PER_M, MAP_PX_MIN, MAP_PX_MAX = 5.0, 0.25, 80.0      # zoom of the map
MAP_VEIL = {False: ("#0d1211", 120), True: ("#ffffff", 70)} # layer over the street map (dark, light theme), so that the paths stand out
MAP_LINE_ALPHA = 90                                         # grid lines over the street map
IC_TAKEOFF, IC_LAND = 0xE898, 0xE896                        # signs of the take-off and landing points (font "Segoe MDL2 Assets")
MAP_GRID_MIN_PX = 28                                        # smallest distance between two grid lines
TRAIL_POINTS = 4000
CAM_AZ_DEG, CAM_EL_DEG, CAM_DIST_M = -130.0, 22.0, 11.0     # start position of the 3-D camera
CAM_DIST_MIN, CAM_DIST_MAX = 3.0, 160.0
DRONE_ARM_M = 0.38                                          # drawn slightly larger than the real 0.25 m
CHART_WINDOW_S = 20.0
STICK_DEADBAND = 0.06
AXIS_DEADBAND = 0.15                                        # left stick: a small sideways slip while climbing must not turn the drone
SLIDE_OK = 0.96                                             # share of the track after which a slide counts as confirmed
WP_RADIUS_PX = 13
CREDIT = "© OpenStreetMap contributors"                     # licence of the street map, must stay visible
SMALL_VIEW_PX = 420                                         # a view narrower than this is drawn as the small picture in the corner (attribute pip = None)
MAP_HINT = "Chuột phải: đặt hoặc sửa điểm   Kéo chuột trái: dời bản đồ, dời điểm   Lăn chuột: phóng to   Nháy đúp: bám theo drone"
LIGHT_ON = False
# ========================================================================


def set_theme(light):
    """Every widget reads the colours when it paints, so changing them here and repainting is enough."""
    globals().update(LIGHT if light else DARK, LIGHT_ON=bool(light))


def alpha(color, a):
    q = QColor(color)
    q.setAlpha(a)
    return q


def font(size, bold=False):
    f = QFont(FONT, size)
    f.setBold(bold)
    return f


def icon_font(size):
    return QFont(ICON_FONT, size)


def nice_step(raw):
    e = 10 ** math.floor(math.log10(max(raw, 1e-9)))
    return next(m * e for m in (1, 2, 5, 10) if m * e >= raw * 0.999)


def rot_body_to_ned(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


class Scene:
    """What the map and the 3-D view draw. Positions are NED metres; z0 is the ground level."""

    def __init__(self):
        self.pos = np.zeros(3)
        self.att = np.zeros(3)
        self.z0 = 0.0
        self.rope = 2.0
        self.sp = None                  # set-point produced by Simulink
        self.wps = []                   # waypoints [x north, y east, height above the ground, kind]; take-off point first, landing point last
        self.wp_active = None           # index of the waypoint the drone flies to
        self.preview = None             # (N, 3) preview path
        self.preview_ok = True
        self.fence_c, self.fence_r = np.zeros(2), 300.0
        self.payload_tcn = None         # offset drone -> payload, NED [m]
        self.payload_ref = None
        self.trail = deque(maxlen=TRAIL_POINTS)
        self.valid = False

    def height(self, z=None):
        return self.z0 - (self.pos[2] if z is None else z)


class MapView(QWidget):
    """Top view: north up, east right.  Right click = new waypoint (or edit the one under the mouse), left drag = move the map or a waypoint, wheel = zoom,
    double click = follow the drone again."""
    menu = pyqtSignal(float, float, int, QPoint)            # x, y, index of the waypoint under the mouse (-1 = none), screen position
    wp_moved = pyqtSignal(int, float, float)
    clicked = pyqtSignal()

    def __init__(self, scene):
        super().__init__()
        self.s, self.ppm, self.center, self.follow = scene, MAP_PX_PER_M, np.zeros(2), True
        self._drag, self._mouse, self._wp = None, None, -1
        self.left_pad, self.pip, self.hint = 0, None, MAP_HINT
        self.tiles = None                                   # gcs_map.TileMap: street map under the grid
        self.legend = ()                                    # (name of a colour, text): drawn under the hint; the flown path is then on top of the planned one
        self.setMouseTracking(True)

    def to_px(self, x, y):
        return QPointF(self.width() / 2 + (y - self.center[1]) * self.ppm, self.height() / 2 - (x - self.center[0]) * self.ppm)

    def to_m(self, q):
        return self.center[0] - (q.y() - self.height() / 2) / self.ppm, self.center[1] + (q.x() - self.width() / 2) / self.ppm

    def small(self):
        return self.width() < SMALL_VIEW_PX if self.pip is None else self.pip

    def wp_at(self, q):
        for i in range(len(self.s.wps) - 1, -1, -1):
            c = self.to_px(*self.s.wps[i][:2])
            if math.hypot(c.x() - q.x(), c.y() - q.y()) <= WP_RADIUS_PX + 2:
                return i
        return -1

    def wheelEvent(self, e):
        q = e.pos()
        x0, y0 = self.to_m(q)
        self.ppm = min(max(self.ppm * 1.2 ** (e.angleDelta().y() / 120), MAP_PX_MIN), MAP_PX_MAX)
        if not self.follow:
            x1, y1 = self.to_m(q)
            self.center += np.array([x0 - x1, y0 - y1])
        self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._wp = -1 if self.small() else self.wp_at(e.pos())
            self._drag = (e.pos(), self.center.copy())
        self.clicked.emit() if not self.small() else None

    def mouseMoveEvent(self, e):
        self._mouse = e.pos()
        if self._drag and not self.small():
            d = e.pos() - self._drag[0]
            if self._wp >= 0:
                if d.manhattanLength() > 3:
                    self.wp_moved.emit(self._wp, *self.to_m(e.pos()))
            else:
                if d.manhattanLength() > 4:
                    self.follow = False
                if not self.follow:
                    self.center = self._drag[1] + np.array([d.y(), -d.x()]) / self.ppm
        self.update()

    def mouseReleaseEvent(self, e):
        self._drag = None
        if self.small():
            self.clicked.emit()
        elif e.button() == Qt.RightButton:
            self.menu.emit(*self.to_m(e.pos()), self.wp_at(e.pos()), e.globalPos())

    def leaveEvent(self, e):
        self._mouse = None

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.LeftButton and not self.small():
            self.follow = True

    def paintEvent(self, _):
        s, small = self.s, self.small()
        ppm = self.ppm
        if small:                                           # the picture in the corner always follows the drone
            self.ppm = ppm * 0.5
            keep, self.center = self.center, s.pos[:2].copy()
        elif self.follow:
            err = s.pos[:2] - self.center                   # the map moves only when the drone leaves the middle third
            half = np.array([self.height(), self.width()]) / self.ppm / 6
            self.center = self.center + np.clip(err - np.clip(err, -half, half), -50, 50) * 0.2
        g = QPainter(self)
        g.setRenderHint(QPainter.Antialiasing)
        g.fillRect(self.rect(), QColor(C_MAP))
        street = self.tiles is not None and self.tiles.draw(g, self)
        if street:
            g.fillRect(self.rect(), alpha(*MAP_VEIL[LIGHT_ON]))
        step = nice_step(MAP_GRID_MIN_PX / self.ppm)
        (x1, y0), (x0, y1) = self.to_m(QPointF(0, 0)), self.to_m(QPointF(self.width(), self.height()))
        g.setFont(font(8))
        for lo, hi, horizontal in ((x0, x1, True), (y0, y1, False)):
            for i in range(math.ceil(lo / step), math.floor(hi / step) + 1):
                m, major = i * step, i % 5 == 0
                if street and not major:
                    continue
                g.setPen(QPen(alpha(C_INK2, MAP_LINE_ALPHA) if street else QColor(C_MAP_MAJOR if major else C_MAP_GRID), 1.8 if i == 0 else 1))
                q = self.to_px(m, m)
                if horizontal:
                    g.drawLine(QPointF(0, q.y()), QPointF(self.width(), q.y()))
                else:
                    g.drawLine(QPointF(q.x(), 0), QPointF(q.x(), self.height()))
                if major and not small:
                    g.setPen(QColor(C_INK if street else C_INK2))
                    if horizontal:
                        g.drawText(QRectF(self.width() - 60, q.y() - 15, 55, 14), Qt.AlignRight, f"{m:g}")
                    else:
                        g.drawText(QPointF(q.x() + 3, 12), f"{m:g}")
        c, r = self.to_px(*s.fence_c), s.fence_r * self.ppm
        g.setPen(QPen(QColor(C_BAD), 1.4, Qt.DashLine))
        g.setBrush(Qt.NoBrush)
        g.drawEllipse(c, r, r)
        self._home(g, c)
        paths = [(s.trail, C_TRAIL, 1.4), (s.preview, C_PATH if s.preview_ok else C_BAD, 2.6)]
        for path, col, width in reversed(paths) if self.legend else paths:
            if path is not None and len(path) > 1:
                g.setPen(QPen(QColor(col), width))
                g.drawPolyline(QPolygonF([self.to_px(p[0], p[1]) for p in path]))
        number = 0
        for i, (x, y, h, kind) in enumerate(s.wps):
            q, number = self.to_px(x, y), number + (kind == core.WP)
            g.setPen(QPen(QColor("#ffffff"), 2))
            g.setBrush(QColor(C_TCN if i == s.wp_active else C_WP))
            rad = 5 if small else WP_RADIUS_PX
            box = QRectF(q.x() - rad, q.y() - rad, 2 * rad, 2 * rad)
            g.drawEllipse(box) if kind == core.WP else g.drawRoundedRect(box, 4, 4)
            if not small:
                g.setFont(font(9, True) if kind == core.WP else icon_font(10))
                g.drawText(box, Qt.AlignCenter, str(number) if kind == core.WP else chr(IC_TAKEOFF if kind == core.WP_TAKEOFF else IC_LAND))
                self._label(g, QPointF(q.x() + 18, q.y() + 4), f"{h:.1f} m" if kind == core.WP else f"{core.KIND_NAMES[kind]} {h:.1f} m", street)
        if s.valid:
            self._drone(g)
        if small:
            self.ppm, self.center = ppm, keep
            g.setPen(QPen(QColor(C_GRID_MAJOR), 1))
            g.setBrush(Qt.NoBrush)
            g.drawRect(self.rect().adjusted(0, 0, -1, -1))
            g.setPen(QColor(C_INK2))
            g.setFont(font(8))
            g.drawText(QPointF(8, 16), "Bản đồ   (bấm để phóng to)")
            return
        if street:
            credit = CREDIT + ("   (mất mạng)" if self.tiles.failed else "")
            self._label(g, QPointF(self.width() - g.fontMetrics().horizontalAdvance(credit) - 66, 14), credit, True)
        hint = self.hint
        if self._mouse is not None:
            x, y = self.to_m(self._mouse)
            hint = f"x = {x:.1f} m, y = {y:.1f} m      " + hint
        self._label(g, QPointF(self.left_pad, 32 if street else 28), hint, street, C_INK if street else C_INK2)
        for i, (col, text) in enumerate(self.legend):
            g.setPen(QPen(QColor(globals()[col]), 2.6))
            g.drawLine(QPointF(self.left_pad, 42 + 17 * i), QPointF(self.left_pad + 18, 42 + 17 * i))
            g.setPen(QColor(C_INK))
            g.drawText(QPointF(self.left_pad + 24, 46 + 17 * i), text)

    @staticmethod
    def _label(g, q, text, plate, color=None):
        """Small text; plate = box behind it, needed over the street map."""
        g.setFont(font(8))
        if plate:
            r = QRectF(g.fontMetrics().boundingRect(text)).translated(q)
            g.setPen(Qt.NoPen)
            g.setBrush(alpha(C_PANEL, 205))
            g.drawRoundedRect(r.adjusted(-4, -1, 4, 1), 3, 3)
        g.setPen(QColor(color or C_INK))
        g.drawText(q, text)

    def _home(self, g, c):
        g.setPen(QPen(QColor(C_INK), 1.6))
        g.setBrush(QColor(C_BUTTON))
        g.drawEllipse(c, 9, 9)
        g.setFont(font(8, True))
        g.drawText(QRectF(c.x() - 9, c.y() - 9, 18, 18), Qt.AlignCenter, "H")

    def _drone(self, g):
        s = self.s
        if s.sp is not None:
            g.setPen(QPen(QColor(C_PATH), 2))
            g.setBrush(Qt.NoBrush)
            q = self.to_px(s.sp[0], s.sp[1])
            g.drawLine(q + QPointF(-6, 0), q + QPointF(6, 0))
            g.drawLine(q + QPointF(0, -6), q + QPointF(0, 6))
        q = self.to_px(s.pos[0], s.pos[1])
        for off, col, fill in ((s.payload_ref, C_REF, False), (s.payload_tcn, C_TCN, True)):
            if off is not None:
                b = self.to_px(s.pos[0] + off[0], s.pos[1] + off[1])
                g.setPen(QPen(QColor(col), 1.6))
                g.drawLine(q, b)
                g.setBrush(QColor(col) if fill else Qt.NoBrush)
                g.drawEllipse(b, 4 if fill else 6.5, 4 if fill else 6.5)
        g.save()
        g.translate(q)
        g.rotate(math.degrees(s.att[2]))
        g.setPen(QPen(QColor("#ffffff"), 1.6))
        g.setBrush(QColor(C_BAD))
        g.drawPolygon(QPolygonF([QPointF(0, -15), QPointF(10, 11), QPointF(0, 5), QPointF(-10, 11)]))
        g.restore()


class View3D(QWidget):
    """3-D view that follows the drone. Left drag = rotate, wheel = distance."""
    clicked = pyqtSignal()

    def __init__(self, scene):
        super().__init__()
        self.s, self.az, self.el, self.dist = scene, math.radians(CAM_AZ_DEG), math.radians(CAM_EL_DEG), CAM_DIST_M
        self.look, self._drag = np.zeros(3), None
        self.moved, self.left_pad, self.pip = False, 0, None      # left_pad: free space for the tool strip when this view is the large one

    def wheelEvent(self, e):
        self.dist = min(max(self.dist * 0.87 ** (e.angleDelta().y() / 120), CAM_DIST_MIN), CAM_DIST_MAX)
        self.update()

    def mousePressEvent(self, e):
        self._drag, self.moved = e.pos(), False

    def mouseReleaseEvent(self, e):
        self._drag = None
        if not self.moved:
            self.clicked.emit()

    def mouseMoveEvent(self, e):
        if self._drag is not None:
            d = e.pos() - self._drag
            if not self.moved and d.manhattanLength() < 5:
                return
            self.moved, self._drag = True, e.pos()
            self.az += d.x() * 0.008
            self.el = min(max(self.el + d.y() * 0.008, math.radians(-5)), math.radians(89))
            self.update()

    def _camera(self):
        # world here: x north, y east, z UP (height above the ground)
        ce, se, ca, sa = math.cos(self.el), math.sin(self.el), math.cos(self.az), math.sin(self.az)
        back = np.array([ce * ca, ce * sa, se])
        right = np.array([sa, -ca, 0.0])
        up = np.array([-se * ca, -se * sa, ce])
        self.eye, self.R = self.look + back * self.dist, np.stack([right, up, back])
        self.f = 0.95 * min(self.width(), self.height() * 1.2)

    def project(self, P):
        """(N, 3) world -> screen; points behind the camera become NaN."""
        q = (np.atleast_2d(P) - self.eye) @ self.R.T
        d = -q[:, 2]
        d = np.where(d > 0.2, d, np.nan)
        return np.stack([self.width() / 2 + self.f * q[:, 0] / d, self.height() / 2 - self.f * q[:, 1] / d], axis=1)

    def _line(self, g, P, pen):
        g.setPen(pen)
        px, run = self.project(P), []
        for a in list(px) + [np.array([np.nan, np.nan])]:
            if np.isfinite(a).all() and abs(a[0]) < 2e4 and abs(a[1]) < 2e4:
                run.append(QPointF(*a))
            else:
                if len(run) > 1:
                    g.drawPolyline(QPolygonF(run))
                run = []

    def up(self, ned):
        ned = np.atleast_2d(np.asarray(ned, dtype=float))
        return np.stack([ned[:, 0], ned[:, 1], self.s.z0 - ned[:, 2]], axis=1)

    def paintEvent(self, _):
        s = self.s
        body = self.up(s.pos)[0]
        self.look = self.look + 0.25 * (body - np.array([0, 0, 0.4 * s.rope]) - self.look)
        self._camera()
        g = QPainter(self)
        g.setRenderHint(QPainter.Antialiasing)
        g.fillRect(self.rect(), QColor(C_PANEL))
        ext = max(20.0, 2.2 * self.dist)
        step = nice_step(ext / 14)
        cx, cy = round(self.look[0] / step) * step, round(self.look[1] / step) * step
        n = int(ext / step)
        for i in range(-n, n + 1):
            for horizontal in (True, False):
                m = (cx if horizontal else cy) + i * step
                u = np.linspace(-ext, ext, 25)
                P = np.stack([np.full(25, m), cy + u, np.zeros(25)], 1) if horizontal else np.stack([cx + u, np.full(25, m), np.zeros(25)], 1)
                self._line(g, P, QPen(QColor(C_GRID_MAJOR if round(m / step) % 5 == 0 else C_GRID), 1))
        if len(s.trail) > 1:
            self._line(g, self.up(np.array(s.trail)), QPen(QColor(C_TRAIL), 1.6))
        if s.preview is not None and len(s.preview) > 1:
            self._line(g, self.up(s.preview), QPen(QColor(C_PATH if s.preview_ok else C_BAD), 2.2, Qt.DashLine))
        if s.valid:
            self._line(g, np.array([body, [body[0], body[1], 0]]), QPen(QColor(C_GRID_MAJOR), 1.2, Qt.DotLine))
            R = rot_body_to_ned(*s.att)
            for off, col, w in ((s.payload_ref, C_REF, 1.6), (s.payload_tcn, C_TCN, 2.6)):
                if off is not None:
                    b = body + np.array([off[0], off[1], -off[2]])
                    self._line(g, np.array([body, b]), QPen(QColor(col), w))
                    q = self.project(b)[0]
                    if np.isfinite(q).all():
                        rad = max(self.f * 0.13 / max(np.linalg.norm(b - self.eye), 0.5), 3)
                        solid = col == C_TCN
                        g.setPen(QPen(QColor(col), 1.8))
                        g.setBrush(QColor(col) if solid else Qt.NoBrush)
                        g.drawEllipse(QPointF(*q), rad if solid else 1.5 * rad, rad if solid else 1.5 * rad)
            a = DRONE_ARM_M / math.sqrt(2)
            tips = np.array([[a, a, 0], [-a, -a, 0], [a, -a, 0], [-a, a, 0]])
            to_w = lambda B: body + (np.atleast_2d(B) @ R.T) * np.array([1, 1, -1])
            for i in (0, 2):
                self._line(g, to_w(tips[i:i + 2]), QPen(QColor(C_INK), 3.2))
            ang = np.linspace(0, 2 * np.pi, 21)
            for i, t in enumerate(tips):
                ring = np.stack([t[0] + 0.17 * np.cos(ang), t[1] + 0.17 * np.sin(ang), np.full(21, -0.04)], 1)
                self._line(g, to_w(ring), QPen(QColor(C_BAD if i in (0, 2) else C_INK2), 1.8))
        if self.width() < SMALL_VIEW_PX if self.pip is None else self.pip:
            g.setPen(QPen(QColor(C_GRID_MAJOR), 1))
            g.setBrush(Qt.NoBrush)
            g.drawRect(self.rect().adjusted(0, 0, -1, -1))
            g.setPen(QColor(C_INK2))
            g.setFont(font(8))
            g.drawText(QPointF(8, 16), "3D   (bấm để phóng to)")
            return
        g.setFont(font(9))
        y = 20
        g.translate(self.left_pad, 0)
        for col, txt in ((C_TCN, "Tải theo ước lượng của TCN"), (C_REF, "Tải theo cảm biến khớp (đối chiếu)")):
            g.setPen(QPen(QColor(col), 2))
            g.setBrush(QColor(col) if col == C_TCN else Qt.NoBrush)
            g.drawEllipse(QPointF(14, y - 4), 4.5, 4.5)
            g.setPen(QColor(C_INK))
            g.drawText(QPointF(26, y), txt)
            y += 18
        g.setPen(QColor(C_INK2))
        g.setFont(font(8))
        g.drawText(QPointF(8, 66), "Đầu mũi drone: hai cánh quạt đỏ   Kéo chuột: xoay   Lăn chuột: xa/gần")


class StickPad(QWidget):
    """One virtual stick; value = (right, up) in -1..1; springs back when released. Taking it with the mouse cancels its keys."""
    grabbed = pyqtSignal()

    def __init__(self, labels, axis_deadband=0.0):
        super().__init__()
        self.labels, self.axis_db, self.val, self.held = labels, axis_deadband, np.zeros(2), False
        self.keys = np.zeros(2)
        self.setFixedSize(172, 190)

    def value(self):
        v = self.val if self.held else self.keys
        if self.axis_db > 0:                                # each axis has its own dead zone
            return np.sign(v) * np.maximum(np.abs(v) - self.axis_db, 0.0) / (1 - self.axis_db)
        n = float(np.linalg.norm(v))
        return np.zeros(2) if n < STICK_DEADBAND else v * min(1.0, (n - STICK_DEADBAND) / (1 - STICK_DEADBAND)) / n

    def _set(self, q):
        v = np.array([q.x() - 86, 86 - q.y()]) / 62
        n = np.linalg.norm(v)
        self.val = v / n if n > 1 else v
        self.update()

    def mousePressEvent(self, e):
        self.held = True
        self.keys = np.zeros(2)
        self.grabbed.emit()
        self._set(e.pos())

    def mouseMoveEvent(self, e):
        if self.held:
            self._set(e.pos())

    def mouseReleaseEvent(self, e):
        self.release()

    def release(self):
        self.held, self.val = False, np.zeros(2)
        self.update()

    def paintEvent(self, _):
        g = QPainter(self)
        g.setRenderHint(QPainter.Antialiasing)
        c, on = QPointF(86, 86), self.isEnabled()
        g.setPen(QPen(alpha(C_INK, 170 if on else 70), 2))
        g.setBrush(alpha(C_PAD, 110))
        g.drawEllipse(c, 80, 80)
        g.setPen(QPen(alpha(C_INK, 60), 1))
        g.drawEllipse(c, 40, 40)
        g.drawLine(QPointF(24, 86), QPointF(148, 86))
        g.drawLine(QPointF(86, 24), QPointF(86, 148))
        g.setPen(QColor(C_INK if on else C_INK2))
        g.setFont(font(8))
        up, down, left, right, title = self.labels
        for txt, r, al in ((up, QRectF(26, 7, 120, 18), Qt.AlignCenter), (down, QRectF(26, 146, 120, 18), Qt.AlignCenter),
                           (left, QRectF(12, 89, 60, 18), Qt.AlignLeft), (right, QRectF(100, 89, 60, 18), Qt.AlignRight)):
            g.drawText(r, al, txt)
        v = self.val if self.held else self.keys
        g.setPen(QPen(QColor(C_INK if on else C_INK2), 2))
        g.setBrush(QColor(C_TCN) if on and np.any(self.value()) else alpha(C_INK, 90 if on else 30))
        g.drawEllipse(QPointF(86 + 58 * v[0], 86 - 58 * v[1]), 20, 20)
        g.setPen(QColor(C_INK))
        g.setFont(font(8, True))
        g.drawText(QRectF(0, 170, 172, 18), Qt.AlignCenter, title)


class SlideConfirm(QFrame):
    """Bar in the middle of the view: the action starts only when the knob is dragged to the right end."""
    confirmed = pyqtSignal(str)

    class Track(QWidget):
        done = pyqtSignal()

        def __init__(self):
            super().__init__()
            self.x, self.grab, self.text = 0.0, None, ""
            self.setFixedSize(330, 44)

        def _span(self):
            return self.width() - self.height()

        def mousePressEvent(self, e):
            if abs(e.x() - self.x * self._span() - self.height() / 2) <= self.height() / 2:
                self.grab = e.x() - self.x * self._span()

        def mouseMoveEvent(self, e):
            if self.grab is not None:
                self.x = min(max((e.x() - self.grab) / self._span(), 0.0), 1.0)
                self.update()

        def mouseReleaseEvent(self, e):
            ok = self.grab is not None and self.x >= SLIDE_OK
            self.grab, self.x = None, 0.0
            self.update()
            if ok:
                self.done.emit()

        def paintEvent(self, _):
            g = QPainter(self)
            g.setRenderHint(QPainter.Antialiasing)
            h, x = self.height(), self.x * self._span()
            g.setPen(Qt.NoPen)
            g.setBrush(QColor(C_BUTTON))
            g.drawRoundedRect(QRectF(self.rect()), h / 2, h / 2)
            g.setBrush(QColor(C_OK))
            g.drawRoundedRect(QRectF(0, 0, x + h, h), h / 2, h / 2)
            g.setPen(QColor(C_INK))
            g.setFont(font(10, True))
            g.drawText(QRectF(h, 0, self.width() - h, h), Qt.AlignCenter, self.text)
            g.setBrush(QColor("#ffffff"))
            g.drawEllipse(QRectF(x + 3, 3, h - 6, h - 6))
            g.setPen(QColor(C_SELECTED_INK))
            g.setFont(icon_font(13))
            g.drawText(QRectF(x, 0, h, h), Qt.AlignCenter, chr(0xE76C))

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("float")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 8, 8, 8)
        self.title, self.extra, self.track, self.action = QLabel(), QHBoxLayout(), self.Track(), ""
        self.title.setFont(font(10, True))
        x = QToolButton(text=chr(0xE711))
        x.setFont(icon_font(10))
        x.clicked.connect(self.hide)
        lay.addWidget(self.title)
        lay.addLayout(self.extra)
        lay.addWidget(self.track)
        lay.addWidget(x)
        self.track.done.connect(self._done)
        self.hide()

    def ask(self, action, title):
        self.action = action
        self.title.setText(title)
        self.track.text = "Trượt để xác nhận"
        self.show()
        self.adjustSize()
        self.raise_()

    def _done(self):
        self.hide()
        self.confirmed.emit(self.action)


class ToolStrip(QFrame):
    """Vertical row of buttons (icon above text) on the left side of the view."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("float")
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(4, 4, 4, 4)
        self.lay.setSpacing(2)

    def add(self, code, text, slot, checkable=False):
        b = IconButton(code, text)
        b.setCheckable(checkable)
        b.clicked.connect(slot)
        self.lay.addWidget(b)
        return b


class IconButton(QPushButton):
    def __init__(self, code, text):
        super().__init__()
        self.code, self.label = code, text
        self.setFixedSize(74, 45)
        self.setFocusPolicy(Qt.NoFocus)

    def paintEvent(self, _):
        g = QPainter(self)
        g.setRenderHint(QPainter.Antialiasing)
        on, sel = self.isEnabled(), self.isChecked() or self.isDown()
        g.setPen(Qt.NoPen)
        g.setBrush(QColor(C_YELLOW if sel else C_HOVER if on and self.underMouse() else C_BUTTON if on else C_PANEL))
        g.drawRoundedRect(QRectF(self.rect()), 4, 4)
        g.setPen(QColor(C_SELECTED_INK if sel else C_INK if on else C_OFF_INK))
        g.setFont(icon_font(15))
        g.drawText(QRectF(0, 2, self.width(), 25), Qt.AlignCenter, chr(self.code))
        g.setFont(font(8))
        g.drawText(QRectF(0, 26, self.width(), 17), Qt.AlignCenter, self.label)


class StatusIcon(QWidget):
    """Small icon of the toolbar with a coloured dot; the meaning is in the tooltip."""

    def __init__(self, code, name):
        super().__init__()
        self.code, self.name, self.color = code, name, C_BAD
        self.setFixedSize(40, 38)

    def set(self, text, color):
        self.setToolTip(f"{self.name}: {text}")
        if color != self.color:
            self.color = color
            self.update()

    def paintEvent(self, _):
        g = QPainter(self)
        g.setRenderHint(QPainter.Antialiasing)
        g.setPen(QColor(C_INK))
        g.setFont(icon_font(15))
        g.drawText(QRectF(0, 0, 36, 38), Qt.AlignCenter, chr(self.code))
        g.setPen(QPen(QColor(C_BG), 1.5))
        g.setBrush(QColor(self.color))
        g.drawEllipse(QPointF(32, 28), 5.5, 5.5)


class Switch(QCheckBox):
    """Toggle switch: text on the left, sliding knob on the right."""
    TRACK_W, TRACK_H = 38, 20

    def __init__(self, text, tip, on, slot):
        super().__init__(text)
        self.setToolTip(tip)
        self.setChecked(on)
        self.setFocusPolicy(Qt.NoFocus)                     # the keyboard belongs to the sticks
        self.setCursor(Qt.PointingHandCursor)
        self.setFont(font(9))
        self.setFixedSize(self.fontMetrics().horizontalAdvance(text) + 12 + self.TRACK_W, 30)
        self.toggled.connect(slot)

    def hitButton(self, _):
        return True

    def paintEvent(self, _):
        g = QPainter(self)
        g.setRenderHint(QPainter.Antialiasing)
        on, h = self.isChecked(), self.TRACK_H
        x, y = self.width() - self.TRACK_W - 1, (self.height() - h) / 2
        g.setPen(QColor(C_INK))
        g.setFont(font(9))
        g.drawText(QRectF(0, 0, x, self.height()), Qt.AlignVCenter | Qt.AlignLeft, self.text())
        g.setPen(Qt.NoPen)
        g.setBrush(QColor(C_OK if on else C_INK2))
        g.drawRoundedRect(QRectF(x, y, self.TRACK_W, h), h / 2, h / 2)
        g.setBrush(QColor("#ffffff"))
        g.drawEllipse(QRectF(x + (self.TRACK_W - h if on else 0) + 3, y + 3, h - 6, h - 6))


class Instruments(QWidget):
    """Artificial horizon and compass."""
    PITCH_PX = 1.7                                          # [px per deg]

    def __init__(self, scene):
        super().__init__()
        self.s = scene
        self.setFixedHeight(150)
        self.setMinimumWidth(270)

    def paintEvent(self, _):
        g = QPainter(self)
        g.setRenderHint(QPainter.Antialiasing)
        g.fillRect(self.rect(), QColor(C_PANEL))
        roll, pitch, yaw = (math.degrees(x) for x in self.s.att)
        R = 62
        c = QPointF(self.width() / 2 - R - 12, 68)
        clip = QPainterPath()
        clip.addEllipse(c, R, R)
        g.save()
        g.setClipPath(clip)
        g.translate(c)
        g.rotate(-roll)
        y = pitch * self.PITCH_PX
        g.fillRect(QRectF(-200, y - 400, 400, 400), QColor("#3f7fb8"))
        g.fillRect(QRectF(-200, y, 400, 400), QColor("#7a5a35"))
        g.setPen(QPen(QColor("#ffffff"), 1.6))
        g.drawLine(QPointF(-R, y), QPointF(R, y))
        g.setPen(QPen(QColor("#ffffff"), 1))
        for d in (-30, -20, -10, 10, 20, 30):
            half = 14 if d % 20 else 22
            g.drawLine(QPointF(-half, y - d * self.PITCH_PX), QPointF(half, y - d * self.PITCH_PX))
        g.restore()
        g.setPen(QPen(QColor(C_YELLOW), 3))
        g.drawLine(c + QPointF(-34, 0), c + QPointF(-12, 0))
        g.drawLine(c + QPointF(12, 0), c + QPointF(34, 0))
        g.setBrush(QColor(C_YELLOW))
        g.drawEllipse(c, 1.5, 1.5)
        g.setBrush(Qt.NoBrush)
        g.setPen(QPen(QColor(C_GRID_MAJOR), 2))
        g.drawEllipse(c, R, R)
        k = QPointF(self.width() / 2 + R + 12, 68)
        g.setBrush(QColor(C_BG))
        g.drawEllipse(k, R, R)
        g.setFont(font(9, True))
        for ang, txt in ((0, "B"), (90, "Đ"), (180, "N"), (270, "T")):
            a = math.radians(ang - yaw)
            g.setPen(QColor(C_BAD if txt == "B" else C_INK))
            g.drawText(QRectF(k.x() + 48 * math.sin(a) - 10, k.y() - 48 * math.cos(a) - 9, 20, 18), Qt.AlignCenter, txt)
        g.setPen(QPen(QColor(C_INK2), 1))
        for ang in range(0, 360, 30):
            a = math.radians(ang - yaw)
            g.drawLine(QPointF(k.x() + 58 * math.sin(a), k.y() - 58 * math.cos(a)), QPointF(k.x() + R * math.sin(a), k.y() - R * math.cos(a)))
        g.setPen(QPen(QColor("#ffffff"), 1.4))
        g.setBrush(QColor(C_BAD))
        g.drawPolygon(QPolygonF([k + QPointF(0, -20), k + QPointF(12, 14), k + QPointF(0, 7), k + QPointF(-12, 14)]))
        g.setPen(QColor(C_INK2))
        g.setFont(font(8))
        g.drawText(QRectF(c.x() - 80, 131, 160, 18), Qt.AlignCenter, f"roll {roll:+.1f}°   pitch {pitch:+.1f}°")
        g.drawText(QRectF(k.x() - 60, 131, 120, 18), Qt.AlignCenter, f"hướng mũi {yaw % 360:.0f}°")


class WaypointEditor(QFrame):
    """Small window at the mouse: Enter or a click outside accepts the values, Esc drops them."""
    accepted = pyqtSignal(int, float, float, float, int)    # index (-1 = new point), x, y, height, kind
    removed = pyqtSignal(int)

    def __init__(self, parent, r_max, h_max):
        super().__init__(parent, Qt.Popup)
        self.setObjectName("popup")
        self.index, self.ok = -1, False
        v = QVBoxLayout(self)
        v.setContentsMargins(12, 8, 12, 10)
        self.title = QLabel()
        self.title.setFont(font(10, True))
        v.addWidget(self.title)
        row, self.kinds, self.places = QHBoxLayout(), QButtonGroup(self), {}
        row.setSpacing(4)
        for kind, name in enumerate(core.KIND_NAMES):
            b = QPushButton(name, checkable=True)
            b.setObjectName("tab")
            self.kinds.addButton(b, kind)
            row.addWidget(b)
        self.kinds.buttonClicked[int].connect(self._kind)
        v.addLayout(row)
        f = QFormLayout()
        self.box = []
        for lab, lo, hi in (("x (Bắc)", -r_max, r_max), ("y (Đông)", -r_max, r_max), ("Độ cao", 1.0, h_max)):
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(1)
            s.setSuffix(" m")
            s.setMinimumWidth(110)
            f.addRow(lab, s)
            self.box.append(s)
        v.addLayout(f)
        hint = QLabel("Enter hoặc bấm ra ngoài: nhận\nEsc: bỏ")
        hint.setObjectName("hint")
        v.addWidget(hint)
        self.b_del = QPushButton("Xóa điểm này")
        self.b_del.clicked.connect(self._remove)
        v.addWidget(self.b_del)

    def open(self, index, title, kind, places, blocked, pos):
        """places = kind -> (x, y, height, smallest height) shown when that kind is chosen; blocked = kind -> reason why it cannot be chosen."""
        self.index, self.ok, self.places = index, True, places
        self.title.setText(title)
        self.b_del.setVisible(index >= 0)
        for k in range(len(core.KIND_NAMES)):
            self.kinds.button(k).setEnabled(k not in blocked)
            self.kinds.button(k).setToolTip(blocked.get(k, ""))
        self.kinds.button(kind).setChecked(True)
        self._kind(kind)
        self.adjustSize()
        self.move(pos + QPoint(14, 8))
        self.show()
        self.box[2].setFocus()
        self.box[2].selectAll()

    def _kind(self, kind):
        """The drone takes off where it stands, so the position of a take-off point cannot be typed."""
        x, y, h, low = self.places[kind]
        self.box[2].setMinimum(low)
        for s, val in zip(self.box, (x, y, h)):
            s.setValue(val)
        for s in self.box[:2]:
            s.setEnabled(kind != core.WP_TAKEOFF)

    def _remove(self):
        self.ok = False
        self.hide()
        self.removed.emit(self.index)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape:
            self.ok = False
            self.hide()
        elif e.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.hide()
        else:
            super().keyPressEvent(e)

    def hideEvent(self, e):
        super().hideEvent(e)
        if self.ok:
            self.ok = False
            for s in self.box:
                s.interpretText()
            self.accepted.emit(self.index, *(s.value() for s in self.box), self.kinds.checkedId())


class StripChart(QWidget):
    """Last CHART_WINDOW_S seconds of two series on one axis."""

    def __init__(self, title, unit, names, min_span):
        super().__init__()
        self.title, self.unit, self.names, self.min_span = title, unit, names, min_span
        self.t, self.y = deque(), deque()
        self.setMinimumHeight(104)

    def add(self, t, a, b):
        self.t.append(t)
        self.y.append((a, b))
        while self.t and t - self.t[0] > CHART_WINDOW_S:
            self.t.popleft()
            self.y.popleft()

    def clear(self):
        self.t.clear()
        self.y.clear()

    def paintEvent(self, _):
        g = QPainter(self)
        g.setRenderHint(QPainter.Antialiasing)
        g.fillRect(self.rect(), QColor(C_PANEL))
        g.setPen(QColor(C_INK))
        g.setFont(font(9, True))
        g.drawText(QPointF(8, 16), f"{self.title} ({self.unit})")
        box = QRectF(40, 40, self.width() - 50, self.height() - 60)
        g.setFont(font(8))
        x = 8
        Y = np.array(self.y, dtype=float) if self.y else np.zeros((0, 2))
        for i, (n, col) in enumerate(zip(self.names, (C_TCN, C_REF))):
            last = f" {Y[-1, i]:+.2f}" if len(Y) and np.isfinite(Y[-1, i]) else ""
            g.setPen(QPen(QColor(col), 2.4))
            g.drawLine(QPointF(x, 29), QPointF(x + 14, 29))
            g.setPen(QColor(C_INK))
            g.drawText(QPointF(x + 18, 33), n + last)
            x += 34 + g.fontMetrics().horizontalAdvance(n + " +00.00")
        ok = Y[np.isfinite(Y)]
        lo, hi = (float(ok.min()), float(ok.max())) if ok.size else (-1.0, 1.0)
        mid, span = 0.5 * (lo + hi), max(1.15 * (hi - lo), self.min_span)
        lo, hi = mid - span / 2, mid + span / 2
        step = nice_step(span / 3.5)
        for i in range(math.ceil(lo / step), math.floor(hi / step) + 1):
            yy = box.bottom() - (i * step - lo) / span * box.height()
            g.setPen(QPen(QColor(C_GRID_MAJOR if i == 0 else C_GRID), 1))
            g.drawLine(QPointF(box.left(), yy), QPointF(box.right(), yy))
            g.setPen(QColor(C_INK2))
            g.drawText(QRectF(0, yy - 8, 36, 16), Qt.AlignRight | Qt.AlignVCenter, f"{i * step:g}")
        g.setPen(QColor(C_INK2))
        g.drawText(QRectF(box.left(), box.bottom() + 2, 80, 18), Qt.AlignLeft, f"-{CHART_WINDOW_S:.0f} s")
        g.drawText(QRectF(box.right() - 80, box.bottom() + 2, 80, 18), Qt.AlignRight, "hiện tại")
        if len(Y) < 2:
            return
        T = np.array(self.t)
        X = box.right() - (T[-1] - T) / CHART_WINDOW_S * box.width()
        g.setClipRect(box)
        for i, col in ((1, C_REF), (0, C_TCN)):
            path, pen_down = QPainterPath(), False
            for px, v in zip(X, Y[:, i]):
                if not math.isfinite(v):
                    pen_down = False
                    continue
                q = QPointF(px, box.bottom() - (v - lo) / span * box.height())
                path.lineTo(q) if pen_down else path.moveTo(q)
                pen_down = True
            g.setPen(QPen(QColor(col), 1.8))
            g.setBrush(Qt.NoBrush)
            g.drawPath(path)


class TorqueBars(QWidget):
    """Roll and pitch torque: part of the TCN and part of the SMC (signed bars from zero) and the TCN share of the total."""

    def __init__(self):
        super().__init__()
        self.tcn, self.smc, self.live = np.zeros(2), np.zeros(2), False
        self.setFixedHeight(142)

    def paintEvent(self, _):
        g = QPainter(self)
        g.setRenderHint(QPainter.Antialiasing)
        g.fillRect(self.rect(), QColor(C_PANEL))
        g.setPen(QColor(C_INK))
        g.setFont(font(9, True))
        g.drawText(QPointF(8, 16), "Moment điều khiển (N·m)")
        span = max(0.4, 1.15 * float(np.max(np.abs([self.tcn, self.smc]))))
        x0, half = 76 + (self.width() - 140) / 2, (self.width() - 140) / 2
        for i, name in enumerate(("Roll", "Pitch")):
            y = 30 + 56 * i
            g.setFont(font(9, True))
            g.setPen(QColor(C_INK))
            g.drawText(QPointF(8, y + 22), name)
            g.setFont(font(8))
            for j, (lab, v, col) in enumerate((("TCN", self.tcn[i], C_TCN), ("SMC", self.smc[i], C_REF))):
                yy = y + 18 * j
                if self.live:
                    g.fillRect(QRectF(min(x0, x0 + v / span * half), yy, abs(v) / span * half, 13), QColor(col))
                g.setPen(QColor(C_INK2))
                g.drawText(QPointF(48, yy + 11), lab)
                g.setPen(QColor(C_INK))
                g.drawText(QPointF(self.width() - 58, yy + 11), f"{v:+.2f}" if self.live else "--")
            tot = self.tcn[i] + self.smc[i]
            g.setPen(QColor(C_INK2))
            txt = f"TCN gánh {100 * self.tcn[i] / tot:.0f}% moment" if self.live and abs(tot) > 0.1 else "moment nhỏ" if self.live else "chưa có dữ liệu"
            g.drawText(QPointF(48, y + 48), txt)
        g.setPen(QPen(QColor(C_GRID_MAJOR), 1))
        g.drawLine(QPointF(x0, 26), QPointF(x0, 130))


class HookView(QWidget):
    """Hook offset estimated by the TCN, seen from above (nose up)."""
    RANGE_M = 0.16

    def __init__(self):
        super().__init__()
        self.r = None
        self.setFixedSize(176, 142)

    def paintEvent(self, _):
        g = QPainter(self)
        g.setRenderHint(QPainter.Antialiasing)
        g.fillRect(self.rect(), QColor(C_PANEL))
        g.setPen(QColor(C_INK))
        g.setFont(font(9, True))
        g.drawText(QPointF(8, 16), "Điểm treo theo TCN")
        c, k = QPointF(52, 78), 42 / self.RANGE_M
        for m in (0.05, 0.10, 0.15):
            g.setPen(QPen(QColor(C_GRID_MAJOR), 1))
            g.setBrush(Qt.NoBrush)
            g.drawEllipse(c, m * k, m * k)
        g.drawLine(QPointF(8, 78), QPointF(96, 78))
        g.drawLine(QPointF(52, 34), QPointF(52, 122))
        g.setFont(font(8))
        g.setPen(QColor(C_INK2))
        g.drawText(QPointF(8, 136), "vòng 5, 10, 15 cm")
        g.setPen(QColor(C_INK))
        if self.r is None:
            g.drawText(QRectF(104, 50, 70, 60), Qt.AlignLeft | Qt.TextWordWrap, "chưa có dữ liệu")
            return
        g.drawText(QPointF(104, 66), f"lx {100 * self.r[0]:+.1f} cm")
        g.drawText(QPointF(104, 84), f"ly {100 * self.r[1]:+.1f} cm")
        g.setPen(QPen(QColor(C_PANEL), 1.5))
        g.setBrush(QBrush(QColor(C_TCN)))
        g.drawEllipse(QPointF(c.x() + np.clip(self.r[1], -.17, .17) * k, c.y() - np.clip(self.r[0], -.17, .17) * k), 6, 6)
