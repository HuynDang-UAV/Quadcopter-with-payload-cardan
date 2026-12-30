"""gcs_log_view.py  -  page "Nhật ký": list of the flight logs, replay on the map and in 3-D, charts with zoom, summary numbers, event text of the app."""
import math
import os
import re
import threading
import time
import unicodedata

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, QSize, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QPolygonF
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMenu, QPlainTextEdit,
                             QPushButton, QScrollArea, QSlider, QStackedWidget, QVBoxLayout, QWidget)

import gcs_log_data as data
import gcs_widgets as w
from gcs_journal import ERROR_MARK

# ============================== PARAMETERS ==============================
LIST_W, ITEM_H, SUMMARY_W = 262, 78, 318             # left list, one flight in it, right summary [px]
PLOT_H, PLOT_TWO_COLUMNS_W = 214, 900            # height of a chart; from this width on the charts stand in two columns
MARGINS = (56, 44, 14, 26)                       # left, top, right, bottom of a chart [px]
ZOOM_STEP, WINDOW_MIN_S = 1.25, 0.2
DRAG_MIN_PX = 6                                  # a shorter drag is a click
PLAY_HZ = 30
SPEEDS = (0.5, 1, 2, 4, 8)
REPLAY_POINTS = 1500                             # points of the drawn paths
FIT_BORDER_M = 4.0
EXPORT_SIZE, EXPORT_SCALE = (900, 380), 3        # exported picture: size in points, pixels per point
EXPORT_DIR = "Anh"
ALL_SIGNALS = "Tự chọn"
# ========================================================================


def colors():
    return (w.C_TCN, w.C_REF, w.C_OK_TEXT, w.C_PATH if w.C_PATH != w.DARK["C_PATH"] else "#c58af9")


def slug(text):
    t = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return re.sub(r"[^A-Za-z0-9]+", "_", "".join(c for c in t if not unicodedata.combining(c))).strip("_").lower()


def envelope(t, y, n_px):
    """At most four points per pixel column (first, smallest, largest, last): the drawn curve keeps every peak."""
    if len(t) <= 4 * n_px:
        return t, y
    e = np.linspace(0, len(t), n_px + 1).astype(int)[:-1]
    lo, hi = np.fmin.reduceat(y, e), np.fmax.reduceat(y, e)
    last = np.append(e[1:], len(t)) - 1
    T = np.stack([t[e], t[e], t[last], t[last]], 1).ravel()
    return T, np.stack([y[e], lo, hi, y[last]], 1).ravel()


def draw_chart(g, size, flight, spec, window, note=True):
    """Draws one chart (background, grid, curves). Returns (box, y range) for the cursor."""
    title, series, compare = spec
    W, H = size
    box = QRectF(MARGINS[0], MARGINS[1], W - MARGINS[0] - MARGINS[2], H - MARGINS[1] - MARGINS[3])
    t0, t1 = window
    g.setRenderHint(QPainter.Antialiasing)
    g.fillRect(QRectF(0, 0, W, H), QColor(w.C_PANEL))
    i0, i1 = np.searchsorted(flight.t, [t0, t1])
    s = slice(max(i0 - 1, 0), min(i1 + 1, flight.n))
    unit = data.META.get(series[0][0], (1, "", ""))[1]
    curves = []
    for col, label, color, dashed in series:
        if col in flight.col:
            curves.append((envelope(flight.t[s], flight.col[col][s] * data.META.get(col, (1,))[0], int(box.width())), color, dashed))
    ok = np.concatenate([c[0][1][np.isfinite(c[0][1])] for c in curves] or [np.zeros(0)])
    lo, hi = (float(ok.min()), float(ok.max())) if ok.size else (-1.0, 1.0)
    span = max(1.12 * (hi - lo), 1e-3 * max(abs(lo), abs(hi)), 1e-6)
    lo, hi = 0.5 * (lo + hi) - span / 2, 0.5 * (lo + hi) + span / 2
    X = lambda t: box.left() + (t - t0) / (t1 - t0) * box.width()
    Y = lambda y: box.bottom() - (y - lo) / span * box.height()
    g.setFont(w.font(8))
    step = w.nice_step(span / 4.5)
    for i in range(math.ceil(lo / step), math.floor(hi / step) + 1):
        g.setPen(QPen(QColor(w.C_GRID_MAJOR if i == 0 else w.C_GRID), 1))
        g.drawLine(QPointF(box.left(), Y(i * step)), QPointF(box.right(), Y(i * step)))
        g.setPen(QColor(w.C_INK2))
        g.drawText(QRectF(0, Y(i * step) - 8, MARGINS[0] - 6, 16), Qt.AlignRight | Qt.AlignVCenter, f"{i * step:.6g}")
    step = w.nice_step((t1 - t0) / max(box.width() / 80, 2))
    for i in range(math.ceil(t0 / step), math.floor(t1 / step) + 1):
        x = X(i * step)
        g.setPen(QPen(QColor(w.C_GRID), 1))
        g.drawLine(QPointF(x, box.top()), QPointF(x, box.bottom()))
        g.setPen(QColor(w.C_INK2))
        g.drawText(QRectF(x - 40, box.bottom() + 3, 80, 16), Qt.AlignCenter, f"{i * step:.6g}")
    g.drawText(QRectF(box.right() - 90, box.bottom() - 17, 86, 16), Qt.AlignRight, "Thời gian (s)")
    g.setFont(w.font(9, True))
    g.setPen(QColor(w.C_INK))
    g.drawText(QPointF(8, 17), title + (f" ({unit})" if unit else ""))
    m = flight.compare(*compare, i0, i1) if compare else None
    if m and note:
        g.setFont(w.font(8))
        g.setPen(QColor(w.C_INK2))
        g.drawText(QRectF(0, 4, W - MARGINS[2], 16), Qt.AlignRight, f"Khi tải đã rời đất: RMSE {m[0]:.2f}{unit},  lệch trung bình {m[1]:+.2f}{unit},  R² {m[2]:.3f}")
    g.save()
    g.setClipRect(box)
    for (t, y), color, dashed in curves:
        g.setPen(QPen(QColor(colors()[color % 4]), 1.6, Qt.DashLine if dashed else Qt.SolidLine))
        good = np.isfinite(y)
        edge = np.flatnonzero(np.diff(np.concatenate([[0], good, [0]])))
        for a, b in zip(edge[::2], edge[1::2]):
            g.drawPolyline(QPolygonF([QPointF(p, q) for p, q in zip(X(t[a:b]), Y(y[a:b]))]))
    g.restore()
    if not curves or not ok.size:
        g.setPen(QColor(w.C_INK2))
        g.drawText(box, Qt.AlignCenter, "Log này không có tín hiệu")
    return box, (lo, span)


def draw_legend(g, flight, spec, i=None):
    """Names of the curves, with the values at sample i."""
    x = 8
    g.setFont(w.font(8))
    for col, label, color, dashed in spec[1]:
        if col not in flight.col:
            continue
        factor, unit, _ = data.META.get(col, (1, "", ""))
        v = flight.col[col][i] * factor if i is not None else math.nan
        text = f"{label}  {v:.3g}{unit if unit.startswith('°') else ' ' + unit}" if math.isfinite(v) else label
        g.setPen(QPen(QColor(colors()[color % 4]), 2.4, Qt.DashLine if dashed else Qt.SolidLine))
        g.drawLine(QPointF(x, 32), QPointF(x + 18, 32))
        g.setPen(QColor(w.C_INK))
        g.drawText(QPointF(x + 23, 36), text)
        x += 44 + g.fontMetrics().horizontalAdvance(text)


class Plot(QWidget):
    """One chart. Drag = zoom to the range, Ctrl + wheel = zoom at the mouse, double click = whole log, click = replay position, right click = save."""

    def __init__(self, page, spec):
        super().__init__()
        self.page, self.spec, self.key, self.pix, self.box, self.drag = page, spec, None, None, None, None
        self.setMouseTracking(True)
        self.setFixedHeight(PLOT_H)

    def time_at(self, x):
        t0, t1 = self.page.window
        return min(max(t0 + (x - self.box.left()) / self.box.width() * (t1 - t0), t0), t1)

    def x_at(self, t):
        t0, t1 = self.page.window
        return self.box.left() + (t - t0) / (t1 - t0) * self.box.width()

    def paintEvent(self, _):
        f, ratio = self.page.flight, self.devicePixelRatioF()
        if f is None:
            return
        key = (id(f), self.page.window, self.size().width(), self.size().height(), w.C_BG, ratio)
        if key != self.key:
            self.pix = QPixmap(self.size() * ratio)
            self.pix.setDevicePixelRatio(ratio)
            g = QPainter(self.pix)
            self.box, self.yr = draw_chart(g, (self.width(), self.height()), f, self.spec, self.page.window)
            g.end()
            self.key = key
        g = QPainter(self)
        g.setRenderHint(QPainter.Antialiasing)
        g.drawPixmap(0, 0, self.pix)
        t = self.page.hover
        i = None if t is None else min(int(np.searchsorted(f.t, t)), f.n - 1)
        draw_legend(g, f, self.spec, i)
        t0, t1 = self.page.window
        if t0 <= self.page.t_now <= t1:
            g.setPen(QPen(QColor(w.C_WARN), 1.2))
            x = self.x_at(self.page.t_now)
            g.drawLine(QPointF(x, self.box.top()), QPointF(x, self.box.bottom()))
        if i is not None and t0 <= t <= t1:
            g.setPen(QPen(QColor(w.C_INK2), 1, Qt.DashLine))
            x = self.x_at(t)
            g.drawLine(QPointF(x, self.box.top()), QPointF(x, self.box.bottom()))
            g.setPen(QColor(w.C_INK2))
            g.drawText(QRectF(x - 60 if x < self.box.right() - 60 else x - 122, self.box.top() + 1, 120, 14), Qt.AlignCenter, f"{t:.2f} s")
        if self.drag and abs(self.drag[1] - self.drag[0]) > DRAG_MIN_PX:
            g.fillRect(QRectF(self.drag[0], self.box.top(), self.drag[1] - self.drag[0], self.box.height()), w.alpha(w.C_TCN, 60))

    def wheelEvent(self, e):
        if e.modifiers() & Qt.ControlModifier and self.box is not None:
            t0, t1 = self.page.window
            c, k = self.time_at(e.pos().x()), ZOOM_STEP ** (-e.angleDelta().y() / 120)
            self.page.set_window(c - (c - t0) * k, c + (t1 - c) * k)
        else:
            e.ignore()                                                    # the page scrolls

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.box is not None:
            self.drag = [e.x(), e.x()]

    def mouseMoveEvent(self, e):
        if self.box is None:
            return
        if self.drag:
            self.drag[1] = min(max(e.x(), self.box.left()), self.box.right())
        self.page.set_hover(self.time_at(e.x()) if self.box.left() <= e.x() <= self.box.right() else None)

    def mouseReleaseEvent(self, e):
        if self.drag and e.button() == Qt.LeftButton:
            (a, b), self.drag = sorted(self.drag), None
            if b - a > DRAG_MIN_PX:
                self.page.set_window(self.time_at(a), self.time_at(b))
            else:
                self.page.seek(self.time_at(a))
            self.update()

    def mouseDoubleClickEvent(self, e):
        self.drag = None
        self.page.whole()

    def contextMenuEvent(self, e):
        m = QMenu(self)
        a = m.addAction("Lưu ảnh biểu đồ này")
        if m.exec_(e.globalPos()) is a:
            self.page.export([self.spec])

    def leaveEvent(self, e):
        self.page.set_hover(None)


class LogPage(QWidget):
    closed = pyqtSignal()
    loaded = pyqtSignal(int, object, str)                                  # token, Flight or None, error text

    def __init__(self, root, journal):
        super().__init__()
        self.root, self.journal = root, journal
        self.flight, self.token, self.hover, self.window, self.t_now = None, 0, None, (0.0, 1.0), 0.0
        self.playing, self.played_at, self.stamp = False, 0.0, None
        self.extra, self.plots = [], []
        self.scene = w.Scene()
        self.scene.fence_r = 0.0
        self.loaded.connect(self.on_loaded)
        self.journal.listeners.append(self.on_line)
        v = QVBoxLayout(self)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(8)
        v.addLayout(self._head())
        h = QHBoxLayout()
        h.setSpacing(8)
        v.addLayout(h, 1)
        self.left = self._list()
        h.addWidget(self.left)
        self.tabs = QStackedWidget()
        for page in (self._replay(), self._charts(), self._events()):
            self.tabs.addWidget(page)
        h.addWidget(self.tabs, 1)
        self.play_timer = QTimer(self, interval=int(1000 / PLAY_HZ), timeout=self.on_play)
        self.show_tab(0)

    # ------------------------------------------------------------------------------------------ layout
    def _button(self, text, slot, name="", checkable=False):
        b = QPushButton(text)
        b.setObjectName(name)
        b.setCheckable(checkable)
        b.setFocusPolicy(Qt.NoFocus)
        b.clicked.connect(slot)
        return b

    def _head(self):
        h = QHBoxLayout()
        h.setSpacing(6)
        h.addWidget(self._button("◀  Màn hình bay", self.closed.emit))
        h.addSpacing(10)
        self.tab_buttons = [self._button(t, lambda _, i=i: self.show_tab(i), "tab", True) for i, t in enumerate(("Xem lại chuyến bay", "Biểu đồ", "Nhật ký sự kiện"))]
        for b in self.tab_buttons:
            h.addWidget(b)
        h.addSpacing(10)
        self.title = QLabel()
        self.title.setFont(w.font(10, True))
        h.addWidget(self.title)
        h.addStretch(1)
        self.status = QLabel()
        self.status.setObjectName("hint")
        h.addWidget(self.status)
        h.addWidget(self._button("Mở file khác...", self.open_file))
        h.addWidget(self._button("Mở thư mục", self.open_folder))
        return h

    def _list(self):
        box = QFrame()
        box.setObjectName("float")
        box.setFixedWidth(LIST_W)
        v = QVBoxLayout(box)
        self.day = QComboBox()
        self.day.currentIndexChanged.connect(self.fill_flights)
        v.addWidget(self.day)
        self.list = QListWidget()
        self.list.setSpacing(1)
        self.list.currentItemChanged.connect(lambda it, _: it is not None and self.load(it.data(Qt.UserRole)))
        v.addWidget(self.list)
        return box

    def _replay(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)
        h = QHBoxLayout()
        h.setSpacing(8)
        v.addLayout(h, 1)
        self.map, self.v3 = w.MapView(self.scene), w.View3D(self.scene)
        for x in (self.map, self.v3):
            x.pip = False
            x.left_pad = 8
            h.addWidget(x, 1)
        self.map.hint = "Kéo: dời   Lăn: phóng to   Nháy đúp: theo drone"
        self.map.legend = (("C_PATH", "Đường đặt"), ("C_TRAIL", "Đường đã bay"))
        self.summary = QLabel()
        self.summary.setAlignment(Qt.AlignTop)
        self.summary.setTextFormat(Qt.RichText)
        self.summary.setWordWrap(True)
        self.summary.setContentsMargins(10, 6, 10, 6)
        area = QScrollArea()
        area.setObjectName("float")
        area.setWidgetResizable(True)
        area.setFixedWidth(SUMMARY_W)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        area.setWidget(self.summary)
        h.addWidget(area)
        self.values = QLabel()
        self.values.setAlignment(Qt.AlignCenter)
        self.values.setObjectName("telemetry")
        v.addWidget(self.values)
        row = QHBoxLayout()
        self.b_play = self._button("▶  Phát", self.toggle_play)
        self.b_play.setFixedWidth(92)
        row.addWidget(self.b_play)
        self.speed = QComboBox()
        for s in SPEEDS:
            self.speed.addItem(f"x{s:g}", s)
        self.speed.setCurrentIndex(SPEEDS.index(1))
        self.speed.setFocusPolicy(Qt.NoFocus)
        row.addWidget(self.speed)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(lambda i: self.flight is not None and self.show_time(self.flight.t[i], False))
        row.addWidget(self.slider, 1)
        self.clock = QLabel()
        self.clock.setMinimumWidth(110)
        self.clock.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        row.addWidget(self.clock)
        v.addLayout(row)
        return page

    def _charts(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        h = QHBoxLayout()
        self.group = QComboBox()
        self.group.addItems([*data.GROUPS, ALL_SIGNALS])
        self.group.currentIndexChanged.connect(self.fill_charts)
        h.addWidget(self.group)
        self.signal = QComboBox()
        self.signal.setMinimumWidth(150)
        self.signal.activated.connect(self.add_signal)
        h.addWidget(self.signal)
        h.addWidget(self._button("Toàn bộ", self.whole))
        h.addWidget(self._button("Đoạn tải đã rời đất", self.airborne))
        hint = QLabel("Kéo ngang: phóng to   Ctrl + lăn chuột: thu phóng")
        hint.setObjectName("hint")
        h.addWidget(hint)
        h.addStretch(1)
        h.addWidget(self._button("Lưu ảnh các biểu đồ", lambda: self.export([p.spec for p in self.plots])))
        v.addLayout(h)
        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        self.area.setFrameShape(QFrame.NoFrame)
        self.host = QWidget()
        self.host.setObjectName("host")
        self.grid = QGridLayout(self.host)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(8)
        self.area.setWidget(self.host)
        v.addWidget(self.area, 1)
        return page

    def _events(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        h = QHBoxLayout()
        self.session = QComboBox()
        self.session.setMinimumWidth(250)
        self.session.currentIndexChanged.connect(self.show_events)
        h.addWidget(self.session)
        self.only_errors = QCheckBox("Chỉ hiện lỗi")
        self.only_errors.toggled.connect(self.show_events)
        h.addWidget(self.only_errors)
        h.addStretch(1)
        v.addLayout(h)
        self.events = QPlainTextEdit(readOnly=True)
        v.addWidget(self.events, 1)
        return page

    # ------------------------------------------------------------------------------------------ list of logs
    def open(self):
        """Called every time the page is shown: newest day and newest flight, unless the user is still looking at another one."""
        days = data.days(self.root)
        newest = data.flights(self.root, days[0]) if days else []
        stamp = (days[0], len(newest), newest[0][0].name) if newest else None
        if stamp != self.stamp:
            self.stamp = stamp
            self.day.blockSignals(True)
            self.day.clear()
            for d in days:
                self.day.addItem(f"Ngày {d[6:8]}/{d[4:6]}/{d[:4]}", d)
            self.day.blockSignals(False)
            self.fill_flights()
        if not days:
            self.title.setText("Chưa có log chuyến bay nào.")
        self.session.blockSignals(True)
        self.session.clear()
        for p in self.journal.sessions():
            s = p.stem.split("_", 2)[2]
            self.session.addItem(f"Phiên {s[6:8]}/{s[4:6]}/{s[:4]}  {s[9:11]}:{s[11:13]}" + ("  (đang mở)" if p == self.journal.path else ""), str(p))
        self.session.blockSignals(False)
        self.show_events()

    def leave(self):
        self.play(False)

    def fill_flights(self):
        self.list.blockSignals(True)
        self.list.clear()
        for p, head in data.flights(self.root, self.day.currentData()) if self.day.currentData() else []:
            par = head.get("params") if isinstance(head.get("params"), dict) else {}
            num = lambda k, d=2: "?" if not math.isfinite(data.scalar(par, k)) else f"{data.scalar(par, k):.{d}f}"
            s = p.stem.split("_")
            dur = data.scalar(head, "t_end") - data.scalar(head, "t_start")
            it = QListWidgetItem(f"{s[1][:2]}:{s[1][2:]}" + (f" ({s[2]})" if len(s) > 2 else "") + (f"    {dur:.0f} s" if math.isfinite(dur) else "")
                                 + ("    bay bằng app" if str(head.get("model", "")).endswith("GCS") else "")
                                 + f"\ndây {num('l', 1)} m, tải {num('sdf_mp')} kg\nlệch {num('sdf_lx')} / {num('sdf_ly')} m, bù TCN {'bật' if data.comp_on(par) else 'tắt'}")
            it.setData(Qt.UserRole, str(p))
            it.setSizeHint(QSize(LIST_W - 50, ITEM_H))
            self.list.addItem(it)
        self.list.blockSignals(False)
        if self.list.count():
            self.list.setCurrentRow(0)

    def open_file(self):
        p, _ = QFileDialog.getOpenFileName(self, "Mở log chuyến bay", str(self.root), "Log chuyến bay (*.csv)")
        if p:
            self.list.setCurrentRow(-1)
            self.load(p)

    def open_folder(self):
        os.startfile(self.journal.folder if self.tabs.currentIndex() == 2 else self.root)

    def load(self, path):
        """Reads the file in a thread: the app keeps sending commands to the drone meanwhile."""
        self.token += 1
        self.play(False)
        self.status.setText("Đang đọc log...")

        def job(token=self.token):
            try:
                self.loaded.emit(token, data.Flight(path), "")
            except Exception as exc:
                self.loaded.emit(token, None, f"Không đọc được {os.path.basename(path)}: {exc}")
        threading.Thread(target=job, daemon=True).start()

    def on_loaded(self, token, flight, error):
        if token != self.token:
            return                                                         # the user has already chosen another log
        self.status.setText(error)
        if flight is None:
            return
        self.flight, self.hover = flight, None
        s = flight.path.stem
        ok = data.STEM.match(s)
        self.title.setText(f"Chuyến {s[9:11]}:{s[11:13]} ngày {s[6:8]}/{s[4:6]}/{s[:4]}" if ok else s)
        self.show_summary()
        c, k = flight.col, max(1, flight.n // REPLAY_POINTS)
        sc = self.scene
        sc.z0, sc.rope, sc.valid = flight.z0, flight.rope, True
        self.track = np.stack([c["pos_x"], c["pos_y"], c["pos_z"]], 1)
        sc.preview = None
        if flight.i_sp is not None:
            sc.preview = np.stack([c["pos_sp_x"], c["pos_sp_y"], c["pos_sp_z"]], 1)[flight.i_sp::k]
        sc.fence_c = self.track[min(data.GROUND_ROWS, flight.n - 1), :2].copy()
        self.slider.blockSignals(True)
        self.slider.setRange(0, flight.n - 1)
        self.slider.blockSignals(False)
        self.signal.clear()
        self.signal.addItem("Thêm tín hiệu...")
        self.signal.addItems(sorted(x for x in c if x != "time"))
        self.extra = [e for e in self.extra if e in c]
        self.window = (0.0, float(flight.t[-1]))
        self.fill_charts()
        self.fit_map()
        self.show_time(flight.t[flight.i_sp or 0])

    def show_summary(self):
        if self.flight is None:
            return
        html, group = "", None
        for label, value, g in self.flight.rows:
            if g != group:
                group = g
                html += f"<tr><td colspan='2' style='padding-top:10px'><b>{g}</b></td></tr>"
            col = w.C_BAD_TEXT if "LẬT" in value else w.C_INK
            html += f"<tr><td style='color:{w.C_INK2}; padding-top:4px'>{label}</td><td align='right' width='46%' style='color:{col}; padding-top:4px; padding-left:8px'>{value}</td></tr>"
        self.summary.setText(f"<table width='100%'>{html}</table>")

    # ------------------------------------------------------------------------------------------ replay
    def fit_map(self):
        P = self.track[np.isfinite(self.track).all(1)][:, :2]
        lo, hi = P.min(0), P.max(0)
        span = np.maximum(hi - lo, 1.0) + 2 * FIT_BORDER_M
        self.map.center, self.map.follow = (lo + hi) / 2, False
        self.map.ppm = min(max(min(self.map.height() / span[0], self.map.width() / span[1]), w.MAP_PX_MIN), w.MAP_PX_MAX)

    def show_time(self, t, move_slider=True):
        f, sc = self.flight, self.scene
        self.t_now = float(min(max(t, 0.0), f.t[-1]))
        i = min(int(np.searchsorted(f.t, self.t_now)), f.n - 1)
        c = f.col
        if move_slider:
            self.slider.blockSignals(True)
            self.slider.setValue(i)
            self.slider.blockSignals(False)
        sc.pos = self.track[i]
        get = lambda k: float(c[k][i]) if k in c else math.nan
        sc.att = np.nan_to_num(np.array([get("att_roll"), get("att_pitch"), get("att_yaw")]))
        sp = np.array([get("pos_sp_x"), get("pos_sp_y"), get("pos_sp_z")])
        sc.sp = sp if np.isfinite(sp).all() else None
        R = w.rot_body_to_ned(*sc.att)
        rod = lambda name: f.rope * (R @ np.array([x[i] for x in getattr(f, name)])) if hasattr(f, name) else None
        sc.payload_ref = rod("rod_true")
        sc.payload_tcn = rod("rod_tcn") if get("tcn_valid") > 0.5 else None
        start = f.i_sp or 0
        sc.trail = self.track[start:i + 1:max(1, f.n // REPLAY_POINTS)]
        self.clock.setText(f"{self.t_now:.1f} / {f.t[-1]:.1f} s")
        cell = lambda a, b: f"<td style='padding:0 13px' align='center'><span style='color:{w.C_INK2}; font-size:8pt'>{a}</span><br><b style='font-size:11pt'>{b}</b></td>"
        num = lambda x, d=1: f"{x:.{d}f}" if math.isfinite(x) else "không có"
        deg = 180 / math.pi
        self.values.setText("<table><tr>" + cell("Độ cao (m)", num(get("alt"))) + cell("Tốc độ ngang (m/s)", num(get("speed_xy"))) + cell("Sai số ngang (m)", num(get("err_xy"), 2))
                            + cell("Roll (°)", num(get("att_roll") * deg)) + cell("Pitch (°)", num(get("att_pitch") * deg))
                            + cell("Góc lắc thật (°)", num(get("swing_deg"))) + cell("Góc lắc theo TCN (°)", num(get("est_swing_deg"))) + "</tr></table>")
        self.map.update()
        self.v3.update()

    def seek(self, t):
        self.show_time(t)
        for p in self.plots:
            p.update()

    def toggle_play(self):
        self.play(not self.playing)

    def play(self, on):
        self.playing = bool(on) and self.flight is not None
        if self.playing and self.t_now >= self.flight.t[-1] - 1e-6:
            self.show_time(self.flight.t[self.flight.i_sp or 0])
        self.b_play.setText("❚❚  Dừng" if self.playing else "▶  Phát")
        self.played_at = time.monotonic()
        self.play_timer.start() if self.playing else self.play_timer.stop()

    def on_play(self):
        now = time.monotonic()
        self.show_time(self.t_now + (now - self.played_at) * self.speed.currentData())
        self.played_at = now
        if self.t_now >= self.flight.t[-1]:
            self.play(False)

    # ------------------------------------------------------------------------------------------ charts
    def show_tab(self, i):
        if i != 0:
            self.play(False)
        self.tabs.setCurrentIndex(i)
        self.left.setVisible(i != 2)                                     # the event text belongs to the app, not to one flight
        self.title.setVisible(i != 2)
        for k, b in enumerate(self.tab_buttons):
            b.setChecked(k == i)

    def fill_charts(self):
        name = self.group.currentText()
        self.signal.setVisible(name == ALL_SIGNALS)
        specs = data.GROUPS.get(name) or [(c, [(c, c, 0, 0)], None) for c in self.extra]
        for p in self.plots:
            self.grid.removeWidget(p)
            p.setParent(None)
            p.deleteLater()
        self.plots = [Plot(self, s) for s in specs]
        self.layout_charts()

    def layout_charts(self):
        n = 2 if self.area.width() >= PLOT_TWO_COLUMNS_W and len(self.plots) > 1 else 1
        for p in self.plots:
            self.grid.removeWidget(p)
        for i, p in enumerate(self.plots):
            self.grid.addWidget(p, i // n, i % n)
            p.show()
        for r in range(self.grid.rowCount() + 1):
            self.grid.setRowStretch(r, 0)
        self.grid.setRowStretch((len(self.plots) + n - 1) // n, 1)
        self.grid.setColumnStretch(0, 1)
        self.grid.setColumnStretch(1, 1 if n == 2 else 0)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        QTimer.singleShot(0, self.layout_charts)

    def add_signal(self, i):
        name = self.signal.itemText(i)
        if i > 0:
            self.extra.remove(name) if name in self.extra else self.extra.append(name)          # chosen a second time: removed
            self.fill_charts()
        self.signal.setCurrentIndex(0)

    def set_window(self, a, b):
        end = float(self.flight.t[-1])
        a, b = max(a, 0.0), min(b, end)
        if b - a < WINDOW_MIN_S:
            m = 0.5 * (a + b)
            a, b = max(m - WINDOW_MIN_S / 2, 0.0), min(m + WINDOW_MIN_S / 2, end)
        self.window = (a, b)
        for p in self.plots:
            p.update()

    def whole(self):
        if self.flight is not None:
            self.set_window(0.0, float(self.flight.t[-1]))

    def airborne(self):
        if self.flight is not None and self.flight.air:
            self.set_window(*(float(self.flight.t[i]) for i in self.flight.air))

    def set_hover(self, t):
        self.hover = t
        for p in self.plots:
            p.update()

    def export(self, specs):
        """Pictures with a white background for the report; the time range is the one on the screen."""
        if self.flight is None or not specs:
            return
        folder = self.journal.folder / EXPORT_DIR / self.flight.path.stem
        folder.mkdir(parents=True, exist_ok=True)
        dark = w.C_BG == w.DARK["C_BG"]
        w.set_theme(True)
        try:
            for spec in specs:
                img = QImage(EXPORT_SIZE[0] * EXPORT_SCALE, EXPORT_SIZE[1] * EXPORT_SCALE, QImage.Format_RGB32)
                img.setDevicePixelRatio(EXPORT_SCALE)
                g = QPainter(img)
                draw_chart(g, EXPORT_SIZE, self.flight, spec, self.window)
                draw_legend(g, self.flight, spec)
                g.end()
                img.save(str(folder / f"{slug(spec[0])}.png"))
        finally:
            w.set_theme(not dark)
        self.status.setText(f"Đã lưu {len(specs)} ảnh vào Logs/{EXPORT_DIR}/{folder.name}")

    # ------------------------------------------------------------------------------------------ event text
    def show_events(self, *_):
        p = self.session.currentData()
        try:
            text = open(p, encoding="utf-8").read().splitlines() if p else []
        except OSError as exc:
            text = [str(exc)]
        if self.only_errors.isChecked():
            text = [x for x in text if ERROR_MARK in x]
        self.events.setPlainText("\n".join(text) or "Không có dòng nào.")
        self.events.verticalScrollBar().setValue(self.events.verticalScrollBar().maximum())

    def on_line(self, line):
        """A new line of the present session."""
        if self.isVisible():
            self.status.setText(line)
            if self.session.currentData() == str(self.journal.path) and (not self.only_errors.isChecked() or ERROR_MARK in line):
                self.events.appendPlainText(line)

    def restyle(self):
        """Texts that carry a colour of their own are written again after a change of the theme."""
        self.show_summary()
        if self.flight is not None:
            self.show_time(self.t_now)
