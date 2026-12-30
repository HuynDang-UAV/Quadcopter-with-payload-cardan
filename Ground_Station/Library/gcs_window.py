"""
gcs_window.py  -  main window of the ground station: flight screen (map, 3-D view, sticks, panels) and the page "Nhật ký" (gcs_log_view.py).

The app only sends commands (/simulink/gcs_cmd). The set-points are computed by the block "GCS Controller" of the Simulink model.
All values typed in the window are kept in config.json (gcs_config.py); InitParamGcs.m reads that file when the model starts.
"""
import ctypes
import math
import sys
import time

import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QFrame, QHBoxLayout, QHeaderView, QLabel, QMainWindow,
                             QMessageBox, QPushButton, QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

import gcs_core as core
import gcs_gazebo
import gcs_sim
import gcs_widgets as w
from gcs_config import APPLIED_FILE, CONFIG_FILE, FLIGHT_LOG_DIR, LOG_DIR, NO_LIMIT, read_json
from gcs_journal import Journal
from gcs_link import TAU_XY_MAX, DemoLink, UdpLink
from gcs_log_view import LogPage
from gcs_map import TileMap
from gcs_sticks import StickShaper

# ============================== PARAMETERS ======================================
# toolbar inputs: key, label, unit, smallest, largest, step, decimals, largest absolute value in the training data of the TCN
PAYLOAD = (("L", "Dây", " m", 0.5, 4.0, 0.1, 2, 2.0), ("mp", "Tải", " kg", 0.01, 1.0, 0.05, 2, 0.8),
           ("lx", "Lệch x", " m", -0.15, 0.15, 0.01, 3, 0.10), ("ly", "Lệch y", " m", -0.15, 0.15, 0.01, 3, 0.10))
SEND_HZ, DRAW_HZ = 50, 30            # commands to the gateway, pictures of the window
FRESH_S = 1.0                        # a topic older than this is shown as lost
ARM_DELAY_S = 0.5                    # the take-off command is sent this long before the ARM request
WIRING_WAIT_S = 3.0                  # a wrong topic must be seen this long before it is reported
ARM_WAIT_S = 20.0                    # give up waiting for the ARM answer
STOP_DELAY_S = 0.55                  # [s] speed x this + v^2 / 2a = stopping distance shown in the panel (offline runs of the stick law, L = 2 m)
KEY_LOST_S = 0.3                     # a stick key that Windows reports as up and that sends no more events for this long is released
ARRIVED_M = 0.5                      # a route step has ended at its point when the set-point rests closer than this to it
STEP_ACK_S = 3.0                     # a step of the route that Simulink has not confirmed after this time stops the route
LAND_SETTLE_S = 2.0                  # rest above the landing point before the descent
TAKEOFF_SETTLE_S = 2.0               # rest at the take-off height before the route or trajectory starts
FOLLOW_M = 0.5                       # on the ground the take-off point moves with the drone when it is farther away than this
TORQUE_TAU_S = 0.4                   # smoothing of the torque bars
PATH_SEARCH = 40                     # points of the drawn path searched ahead of the drone
TOAST_S, TOAST_ERROR_S = 4.0, 9.0
PX4_CLOCK_TOL_S = 2.0                # PX4 started earlier than this before the last change of model.sdf = old payload in Gazebo
TCN_IN_TAU, TCN_IN_ROPE = (12, 13), 17                   # positions inside /simulink/tcn_in
TCN_OUT_RATE, TCN_OUT_VALID = (5, 6), 9                  # d alpha, d beta [rad/s] and the valid flag inside /simulink/tcn_out
WINDOW_SIZE, MIN_SIZE = (1500, 776), (1400, 700)
SIDE_W, PANEL_W, PIP = 410, 300, (290, 196)              # right column, floating panel, small view in the corner [px]
MARGIN = 10
KIN_BOX = 96, 25                                         # input boxes of the panel "Động học" [px]
# icons of the font "Segoe MDL2 Assets"
IC_RUN, IC_STOP, IC_UP, IC_DOWN, IC_HOLD, IC_ROUTE, IC_TRAJ, IC_SPEED, IC_LOG = 0xE768, 0xE71A, 0xE898, 0xE896, 0xE769, 0xE819, 0xE7AD, 0xEC4A, 0xE946
IC_PX4, IC_SIM, IC_TCN, IC_GZ = 0xE704, 0xE950, 0xE99A, 0xF158
# ================================================================================

def style():
    """Style sheet with the colours of the theme in use."""
    return f"""
QWidget {{ font-family: '{w.FONT}'; font-size: 9.5pt; color: {w.C_INK}; }}
QMainWindow, QMessageBox {{ background: {w.C_BG}; }}
QFrame#bar {{ background: {w.C_BG}; border-bottom: 1px solid {w.C_GRID_MAJOR}; }}
QFrame#float, QFrame#popup {{ background: {w.C_PANEL}; border: 1px solid {w.C_GRID_MAJOR}; border-radius: 6px; }}
QLabel#telemetry {{ background: {w.C_OVERLAY}; border: 1px solid {w.C_GRID_MAJOR}; border-radius: 6px; padding: 6px 14px; }}
QLabel#hint {{ color: {w.C_INK2}; }}
QPushButton {{ background: {w.C_BUTTON}; border: none; border-radius: 4px; padding: 7px 10px; }}
QPushButton:hover {{ background: {w.C_HOVER}; }} QPushButton:disabled {{ color: {w.C_OFF_INK}; background: {w.C_OFF}; }}
QPushButton#go {{ background: {w.C_OK}; color: white; font-weight: 600; }} QPushButton#go:hover {{ background: #38bd5c; }} QPushButton#go:disabled {{ color: {w.C_OFF_INK}; background: {w.C_OFF}; }}
QToolButton {{ background: transparent; border: none; padding: 4px; font-family: '{w.ICON_FONT}'; }}
QDoubleSpinBox, QComboBox {{ background: {w.C_FIELD}; border: 1px solid {w.C_GRID_MAJOR}; border-radius: 3px; padding: 2px 5px; selection-background-color: {w.C_TCN}; selection-color: white; }}
QDoubleSpinBox:focus {{ border-color: {w.C_YELLOW}; }} QDoubleSpinBox:disabled {{ color: {w.C_OFF_INK}; background: {w.C_FIELD_OFF}; }}
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width: 0; }}
QComboBox QAbstractItemView {{ background: {w.C_FIELD}; selection-background-color: {w.C_TCN}; selection-color: white; }}
QPlainTextEdit, QTableWidget, QListWidget {{ background: {w.C_BG}; border: 1px solid {w.C_GRID_MAJOR}; font-size: 9pt; gridline-color: {w.C_GRID}; }}
QHeaderView {{ background: {w.C_BG}; }} QHeaderView::section {{ background: {w.C_PANEL}; border: none; padding: 3px; }} QTableCornerButton::section {{ background: {w.C_PANEL}; border: none; }} QTableWidget::item:selected, QListWidget::item:selected {{ background: {w.C_TCN}; color: white; }}
QListWidget::item {{ padding: 4px 6px; border-radius: 4px; }} QListWidget::item:hover:!selected {{ background: {w.C_HOVER}; }}
QPushButton#tab:checked {{ background: {w.C_YELLOW}; color: {w.C_SELECTED_INK}; }}
QScrollArea, QWidget#host {{ background: transparent; border: none; }} QScrollArea#float {{ background: {w.C_PANEL}; border: 1px solid {w.C_GRID_MAJOR}; border-radius: 6px; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QSlider::groove:horizontal {{ height: 6px; background: {w.C_BUTTON}; border-radius: 3px; }} QSlider::sub-page:horizontal {{ background: {w.C_TCN}; border-radius: 3px; }}
QSlider::handle:horizontal {{ width: 16px; margin: -5px 0; border-radius: 8px; background: {w.C_INK}; }}
QCheckBox {{ spacing: 6px; }}
QToolTip {{ background: {w.C_PANEL}; color: {w.C_INK}; border: 1px solid {w.C_GRID_MAJOR}; padding: 4px; }}
QScrollBar:vertical {{ background: {w.C_BG}; width: 9px; }} QScrollBar::handle:vertical {{ background: {w.C_BUTTON}; border-radius: 4px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }} QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; }}
"""


def unbroken(text):
    """Keeps a speed or an acceleration on one line (Qt would break it at the slash)."""
    return text.replace(" m/s", "\u00a0m\u2060/\u2060s")


class Spin(QDoubleSpinBox):
    """Enter gives the keyboard back to the sticks; the wheel changes the value only while the box is being edited."""

    def __init__(self, lo, hi, val, step=0.5, dec=1, suffix=" m"):
        super().__init__()
        self.setRange(lo, hi)
        self.setDecimals(dec)
        self.setSingleStep(step)
        self.setValue(val)
        self.setSuffix(suffix)
        self.setKeyboardTracking(False)
        self.setFocusPolicy(Qt.StrongFocus)

    def keyPressEvent(self, e):
        super().keyPressEvent(e)
        if e.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Escape):
            self.clearFocus()

    def wheelEvent(self, e):
        super().wheelEvent(e) if self.hasFocus() else e.ignore()


class Center(QWidget):
    """Large view with the small view in the corner; everything else floats above them."""

    def __init__(self, app):
        super().__init__()
        self.app = app

    def resizeEvent(self, e):
        self.app.place()


class Main(QMainWindow):
    def __init__(self, cfg):
        super().__init__()
        self.cfg, self.set, demo = cfg, cfg.values, cfg.values["demo"] > 0.5
        self.journal = Journal(LOG_DIR)
        w.set_theme(self.set["light"] > 0.5)
        self.link = DemoLink(self.set) if demo else UdpLink()
        self.sim = None if demo else gcs_sim.SimRunner()
        self.gz = None if demo else gcs_gazebo.GazeboRunner()
        self.keys_down = {}                                              # stick keys held now: (pad, axis, sign) -> [time of the last event, native key]
        self.setWindowTitle("Trạm điều khiển UAV mang tải treo" + (" [CHẠY THỬ]" if demo else ""))
        self.scene = w.Scene()
        self.scene.fence_r = core.FENCE_R
        self.data, self.age, self.pkt_wall, self.arm_info = {}, {}, -1e9, {"n": 0, "text": ""}
        self.seq, self.cmd_id = 0, int(time.time()) % 100000 * 10       # ids differ from those of an earlier run of the app
        self.cmd = np.zeros(core.N_CMD)
        self.arm_n, self.arm_at, self.arm_deadline, self.sent_at = self.cmd_id, None, None, {}
        self.tau = np.zeros((2, 2))
        self.shaper, self.swing = StickShaper(), (None, None)            # swing = direction of the rope and its rate from the TCN, NED [rad, rad/s]
        self.diag, self.last_err, self.err_since = {}, "", None
        self.last_ack = self.last_reject = self.last_state = None
        self.last_t, self.t_air, self.big = time.monotonic(), None, "map"
        self.applied, self.applied_mtime = {}, None
        self.route = self.shape = {"reject": 2}                          # newest previews
        self.path_key, self.toast_until, self.on_path, self.path_i = None, 0.0, None, 0
        self.mission, self.step, self.step_at, self.rest_at = [], 0, 0.0, None    # steps being flown: ("takeoff",), ("route", points), ("traj", code, params, name), ("land",)
        self.tiles = TileMap()
        self._build()
        self.map.tiles = self.tiles
        self.tiles.start()
        if self.gz is not None:
            self.gz.open()
        self.setMinimumSize(*MIN_SIZE)
        self.resize(*WINDOW_SIZE)
        self.on_traj()
        self.tx = QTimer(self, interval=int(1000 / SEND_HZ), timeout=self.transmit)
        self.tx.setTimerType(Qt.PreciseTimer)
        self.tx.start()
        self.rx = QTimer(self, interval=int(1000 / DRAW_HZ), timeout=self.refresh)
        self.rx.start()
        self.say("Chế độ CHẠY THỬ: chuyển động do app tự mô phỏng, không phải kết quả bay." if demo
                 else "Nhập thông số tải ở góc phải, bấm Chạy Sim, đợi Simulink chạy rồi bấm Mở Gazebo.")
        if cfg.note:
            self.error(cfg.note)

    # ------------------------------------------------------------------------------------------ layout
    def _build(self):
        self.setStyleSheet(style())
        root = QWidget()
        self.setCentralWidget(root)
        lay = QVBoxLayout(root)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self._toolbar())
        self.pages, flight = QStackedWidget(), QWidget()                 # flight screen, log page
        lay.addWidget(self.pages, 1)
        self.pages.addWidget(flight)
        self.log_page = LogPage(FLIGHT_LOG_DIR, self.journal)
        self.log_page.closed.connect(self.show_flight)
        self.pages.addWidget(self.log_page)
        row = QHBoxLayout(flight)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        self.center = Center(self)
        row.addWidget(self.center, 1)
        row.addWidget(self._side())
        c = self.center
        self.map, self.v3 = w.MapView(self.scene), w.View3D(self.scene)
        self.map.setParent(c)
        self.v3.setParent(c)
        self.map.menu.connect(self.on_map_menu)
        self.map.wp_moved.connect(self.on_wp_moved)
        self.map.clicked.connect(lambda: self.on_view_click("map"))
        self.v3.clicked.connect(lambda: self.on_view_click("3d"))
        self.pad_l = w.StickPad(("lên", "xuống", "↺ xoay", "xoay ↻", "W S độ cao,  A D xoay"), w.AXIS_DEADBAND)
        self.pad_r = w.StickPad(("tới", "lùi", "trái", "phải", "Phím mũi tên: bay ngang"))
        self.pad_l.setParent(c)
        self.pad_r.setParent(c)
        self.pad_l.grabbed.connect(lambda: self.drop_keys("l"))
        self.pad_r.grabbed.connect(lambda: self.drop_keys("r"))
        self.strip = w.ToolStrip(c)
        self.b_sim = self.strip.add(IC_RUN, "Simulink", self.on_sim_button)
        self.b_sim.setVisible(self.sim is not None)
        self.b_gz = self.strip.add(IC_GZ, "Gazebo", self.on_gz_button)
        self.b_gz.setVisible(self.gz is not None)
        self.b_takeoff = self.strip.add(IC_UP, "Cất cánh", self.ask_takeoff)
        self.b_land = self.strip.add(IC_DOWN, "Hạ cánh", lambda: self.slide_for("land", "Hạ cánh và kết thúc"))
        self.b_hold = self.strip.add(IC_HOLD, "Dừng", self.hold)
        self.panels, self.panel_buttons = {}, {}
        for key, icon, text, build in (("route", IC_ROUTE, "Lộ trình", self._panel_route), ("traj", IC_TRAJ, "Quỹ đạo", self._panel_traj),
                                       ("kin", IC_SPEED, "Động học", self._panel_kin)):
            self.panel_buttons[key] = self.strip.add(icon, text, lambda _, k=key: self.show_panel(k), checkable=True)
            f = QFrame(c)
            f.setObjectName("float")
            v = QVBoxLayout(f)
            v.setContentsMargins(12, 10, 12, 12)
            title = QLabel(text)
            title.setFont(w.font(11, True))
            v.addWidget(title)
            build(v)
            f.hide()
            self.panels[key] = f
        self.strip.add(IC_LOG, "Nhật ký", self.show_log)
        self.slide = w.SlideConfirm(c)
        self.slide.confirmed.connect(self.on_slide)
        self.h_takeoff = Spin(2.0, core.H_MAX, self.set["h_takeoff"])
        self.h_takeoff.valueChanged.connect(self.on_takeoff_height)
        self.slide.extra.addWidget(self.h_takeoff)
        self.telemetry = QLabel(c)
        self.telemetry.setObjectName("telemetry")
        self.telemetry.setAlignment(Qt.AlignCenter)
        self.toast = QLabel(c)
        self.toast.setWordWrap(True)
        self.toast.setAlignment(Qt.AlignCenter)
        self.toast.hide()
        self.editor = w.WaypointEditor(self, core.FENCE_R, core.H_MAX)
        self.editor.accepted.connect(self.on_wp_edit)
        self.editor.removed.connect(self.remove_wp)
        self.setFocusPolicy(Qt.StrongFocus)
        for b in self.findChildren(QPushButton):
            b.setFocusPolicy(Qt.NoFocus)                                 # the keyboard belongs to the sticks
        self.setFocus()

    def _toolbar(self):
        bar = QFrame()
        bar.setObjectName("bar")
        bar.setFixedHeight(48)
        h = QHBoxLayout(bar)
        h.setContentsMargins(0, 0, 12, 0)
        h.setSpacing(6)
        self.mode = QLabel()
        self.mode.setFont(w.font(12, True))
        self.mode.setAlignment(Qt.AlignCenter)
        self.mode.setMinimumWidth(170)
        self.mode.setFixedHeight(48)
        h.addWidget(self.mode)
        h.addSpacing(8)
        self.ic = {"px4": w.StatusIcon(IC_PX4, "PX4"), "gz": w.StatusIcon(IC_GZ, "Gazebo"), "sim": w.StatusIcon(IC_SIM, "Simulink"), "tcn": w.StatusIcon(IC_TCN, "Mạng TCN")}
        for i in self.ic.values():
            h.addWidget(i)
        self.ic["gz"].setVisible(self.gz is not None)
        h.addSpacing(10)
        self.airtime = QLabel(toolTip="Thời gian bay")
        h.addWidget(self.airtime)
        h.addStretch(1)
        self.sw_joy = w.Switch("Joystick", "Bật: hiện hai cần ảo, dùng được phím W A S D và mũi tên.\nTắt: ẩn cần, khóa phím. Đang bay bằng cần thì drone dừng lại và giữ vị trí.",
                               self.set["joystick"] > 0.5, self.on_joystick)
        self.sw_light = w.Switch("Nền sáng", "Đổi giữa giao diện nền tối và nền sáng.", self.set["light"] > 0.5, self.on_theme)
        h.addWidget(self.sw_joy)
        h.addSpacing(8)
        h.addWidget(self.sw_light)
        h.addSpacing(8)
        self.sw_gz = w.Switch("Cửa sổ Gazebo", "Bật: khi khởi động, Gazebo mở cửa sổ 3D.\nTắt: Gazebo chạy ngầm, nhẹ máy hơn.\nChỉ có tác dụng ở lần khởi động Gazebo tiếp theo.",
                              self.set["cua_so_gz"] > 0.5, self.on_gz_window)
        h.addWidget(self.sw_gz)
        h.addStretch(1)
        self.param_note = QLabel()
        h.addWidget(self.param_note)
        h.addSpacing(8)
        self.par = {}
        for key, lab, unit, lo, hi, step, dec, trained in PAYLOAD:
            h.addWidget(QLabel(lab))
            s = self.par[key] = Spin(lo, hi, self.set[key], step, dec, unit)
            s.setFixedWidth(68)
            s.setAlignment(Qt.AlignCenter)
            s.setToolTip(f"Cho phép {lo:g} đến {hi:g}{unit}. Dữ liệu huấn luyện TCN tới {trained:g}{unit}.\n"
                         "Giá trị mới có hiệu lực khi chạy lại Simulink rồi mở lại Gazebo.")
            s.valueChanged.connect(lambda x, k=key: self.save_setting(k, x))
            h.addWidget(s)
        return bar

    def _side(self):
        box = QFrame()
        box.setFixedWidth(SIDE_W)
        v = QVBoxLayout(box)
        v.setContentsMargins(6, 6, 6, 6)
        v.setSpacing(6)
        self.instr = w.Instruments(self.scene)
        v.addWidget(self.instr)
        self.ch_a = w.StripChart("Góc lắc alpha", "độ", ("TCN", "Cảm biến khớp"), 4.0)
        self.ch_b = w.StripChart("Góc lắc beta", "độ", ("TCN", "Cảm biến khớp"), 4.0)
        v.addWidget(self.ch_a, 1)
        v.addWidget(self.ch_b, 1)
        row = QHBoxLayout()
        self.bars, self.hook = w.TorqueBars(), w.HookView()
        row.addWidget(self.bars, 1)
        row.addWidget(self.hook)
        v.addLayout(row)
        return box

    def _info(self, v):
        lab = QLabel()
        lab.setWordWrap(True)
        v.addWidget(lab)
        return lab

    def _nose_box(self, v):
        """Tick box shown in both panels; the two boxes always show the same value."""
        b = QCheckBox("Điều chỉnh tư thế")
        b.setFocusPolicy(Qt.NoFocus)
        b.setChecked(self.set["quay_mui"] > 0.5)
        b.clicked.connect(self.on_nose)
        self.nose_boxes = getattr(self, "nose_boxes", []) + [b]
        v.addWidget(b)

    def on_nose(self, on):
        self.save_setting("quay_mui", on)
        for b in self.nose_boxes:
            b.setChecked(on)

    def nose_ready(self):
        """False when the running block GCS Controller is an older text that cannot turn the nose along a path."""
        s = self.state
        return s is None or round(s[core.N_STATE - 1]) >= core.CHART_NOSE

    def nose(self):
        """(yaw set-point, turning speed) when the nose follows the path, else None."""
        if self.set["quay_mui"] < 0.5 or not self.nose_ready():
            return None
        s = self.state
        return (float(s[30]) if s is not None and self.flying() else 0.0), math.radians(self.set["yaw_rate"])

    def _panel_route(self, v):
        h = QHBoxLayout()
        self.b_mode = {}
        for smooth, text, tip in ((False, "Bay bám", "Bay theo đoạn thẳng ngắn nhất giữa hai điểm, dừng ngắn ở mỗi điểm rẽ."),
                                  (True, "Bay mượt", "Bay qua các điểm trên một đường cong trơn, không dừng (trừ góc rẽ gắt).")):
            b = self.b_mode[smooth] = QPushButton(text, checkable=True)
            b.setObjectName("tab")
            b.setToolTip(tip)
            b.clicked.connect(lambda _, x=smooth: self.on_route_mode(x))
            h.addWidget(b)
        v.addLayout(h)
        hint = self._info(v)
        hint.setText("Chuột phải lên bản đồ để đặt điểm.")
        hint.setObjectName("hint")
        t = self.table = QTableWidget(0, 3)
        t.setHorizontalHeaderLabels(["x (Bắc)", "y (Đông)", "Cao"])
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        t.verticalHeader().setDefaultSectionSize(24)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.setFixedHeight(172)
        t.cellChanged.connect(self.on_table)
        v.addWidget(t)
        h = QHBoxLayout()
        self.b_del, self.b_clear = QPushButton("Xóa điểm cuối"), QPushButton("Xóa hết")
        self.b_del.clicked.connect(lambda: self.remove_wp(len(self.scene.wps) - 1))
        self.b_clear.clicked.connect(self.clear_wps)
        h.addWidget(self.b_del)
        h.addWidget(self.b_clear)
        v.addLayout(h)
        self._nose_box(v)
        self.route_info = self._info(v)
        self.b_route = QPushButton("Bay lộ trình")
        self.b_route.setObjectName("go")
        self.b_route.clicked.connect(lambda: self.go("route"))
        v.addWidget(self.b_route)
        self.show_route_mode()

    def _panel_traj(self, v):
        self.traj = QComboBox()
        for code, name in core.TRAJ_NAMES.items():
            self.traj.addItem(name, code)
        self.traj.currentIndexChanged.connect(self.on_traj)
        v.addWidget(self.traj)
        f = QFormLayout()
        self.tA, self.tB, self.tH = Spin(core.AMP_MIN, core.FENCE_R, 15), Spin(core.AMP_MIN, core.FENCE_R, 8), Spin(0, core.H_MAX, 0)
        self.tn, self.tpsi = Spin(1, core.LAPS_MAX, 2, 1, 0, " vòng"), Spin(-180, 180, 0, 15, 0, "°")
        for s in (self.tA, self.tB, self.tH, self.tn):
            s.valueChanged.connect(self.on_traj_size)
        self.traj_labels = {}
        for key, lab, s in (("A", "", self.tA), ("B", "", self.tB), ("H", "Chênh lệch độ cao", self.tH), ("n", "Số vòng", self.tn), ("psi", "Hướng quỹ đạo", self.tpsi)):
            self.traj_labels[key] = QLabel(lab)
            f.addRow(self.traj_labels[key], s)
        v.addLayout(f)
        self._nose_box(v)
        self.traj_info = self._info(v)
        self.b_traj = QPushButton("Bay quỹ đạo từ vị trí hiện tại")
        self.b_traj.setObjectName("go")
        self.b_traj.clicked.connect(lambda: self.go("traj"))
        v.addWidget(self.b_traj)

    def _panel_kin(self, v):
        a1, a2, v1, j = " m/s²", " m/s³", " m/s", core.KIN_MIN
        for title, rows in (("Giới hạn của lộ trình và quỹ đạo", (("v_xy", "Tốc độ ngang", j[0], 0.5, 1, v1), ("a_xy", "Gia tốc ngang", j[1], 0.2, 1, a1),
                                                                  ("v_z", "Tốc độ lên xuống", j[2], 0.2, 1, v1), ("a_z", "Gia tốc lên xuống", j[3], 0.2, 1, a1))),
                            ("Lái bằng cần", (("stick_v", "Tốc độ khi đẩy hết cần", j[0], 0.5, 1, v1), ("stick_acc", "Gia tốc và lực hãm", j[1], 0.2, 1, a1),
                                              ("stick_swing", "Mức giảm lắc tải", 0.0, 0.1, 1, ""), ("yaw_rate", "Tốc độ xoay mũi", 5.0, 5.0, 0, " °/s"), ("jerk", "Độ gắt", j[4], 1.0, 0, a2)))):
            head = QLabel(title)
            head.setFont(w.font(9, True))
            v.addWidget(head)
            f = QFormLayout()
            f.setVerticalSpacing(3)
            f.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            for key, lab, lo, step, dec, unit in rows:
                x = Spin(lo, self.cfg.range(key)[1], self.set[key], step, dec, unit)
                x.valueChanged.connect(lambda val, k=key: self.save_setting(k, val))
                if key == "stick_swing":
                    x.setToolTip("0: nhạy nhất nhưng tải lắc mạnh. 0.3: mức đề nghị. Lớn hơn: êm hơn nhưng trôi xa hơn.")
                x.setFixedSize(*KIN_BOX)
                f.addRow(lab, x)
            v.addLayout(f)
        self.kin_info = self._info(v)

    def place(self):
        """Positions of everything that floats in the centre."""
        if not hasattr(self, "toast"):
            return
        W, H = self.center.width(), self.center.height()
        big, pip = (self.map, self.v3) if self.big == "map" else (self.v3, self.map)
        big.setGeometry(0, 0, W, H)
        pip.setGeometry(MARGIN, H - PIP[1] - MARGIN, *PIP)
        big.lower()
        pip.raise_()
        self.strip.adjustSize()
        self.strip.move(MARGIN, MARGIN)
        left = self.strip.geometry().right() + MARGIN
        for f in self.panels.values():
            f.setFixedWidth(PANEL_W)
            f.move(left, MARGIN)
            self.fit(f)
        pad_y = H - self.pad_l.height() - MARGIN
        self.pad_l.move(PIP[0] + 2 * MARGIN + 6, pad_y)
        self.pad_r.move(W - self.pad_r.width() - 2 * MARGIN, pad_y)
        shown = next((f for f in self.panels.values() if not f.isHidden()), None)
        x0 = (shown.geometry().right() if shown else left - MARGIN) + MARGIN
        self.map.left_pad = self.v3.left_pad = x0
        self.place_telemetry()
        self.slide.adjustSize()
        self.slide.move(int(max(x0, (x0 + W - self.slide.width()) / 2)), 40)
        tw = min(560, W - x0 - 2 * MARGIN)
        self.toast.setFixedWidth(tw)
        self.toast.adjustSize()
        self.toast.move(int((x0 + W - tw) / 2), 40 if self.slide.isHidden() else 112)
        for p in (self.pad_l, self.pad_r):
            p.setVisible(self.sw_joy.isChecked())
        for x in (self.pad_l, self.pad_r, self.telemetry, self.strip, *self.panels.values(), self.toast, self.slide):
            x.raise_()

    def place_telemetry(self):
        t = self.telemetry
        t.adjustSize()
        y = self.center.height() - MARGIN
        a, b = (self.pad_l.geometry().right(), self.pad_r.x()) if self.sw_joy.isChecked() else (PIP[0] + 2 * MARGIN, self.center.width())
        if b - a < t.width():                                            # narrow window: above the sticks
            y = self.pad_l.y() - 4
        t.move(int((a + b - t.width()) / 2), y - t.height())

    @staticmethod
    def fit(f):
        """Height of a floating panel for the text it holds now."""
        f.layout().activate()
        h = f.layout().heightForWidth(PANEL_W)
        if f.height() != h:
            f.setFixedHeight(h)

    def on_view_click(self, name):
        focus = QApplication.focusWidget()
        if focus is not None and focus is not self:
            focus.clearFocus()
        if name != self.big:
            self.big = name
            self.place()

    def show_panel(self, key):
        for k, f in self.panels.items():
            on = k == key and (f.isHidden())
            f.setVisible(on)
            self.panel_buttons[k].setChecked(on)
        self.path_key = None
        self.place()

    def panel(self):
        return next((k for k, f in self.panels.items() if not f.isHidden()), None)

    # ------------------------------------------------------------------------------------------ helpers
    def say(self, text, error=False):
        self.journal.write(text, error)
        if error and self.armed() and not self.on_flight():
            self.show_flight()                                           # a fault in flight must be seen at once
        self.toast.setText(text)
        self.toast_error = error
        self.style_toast()
        self.toast.show()
        self.toast_until = time.monotonic() + (TOAST_ERROR_S if error else TOAST_S)
        self.place()

    def style_toast(self):
        look = "background: rgba(168,34,44,235); color: white;" if self.toast_error else f"background: {w.C_TOAST}; border: 1px solid {w.C_GRID_MAJOR};"
        self.toast.setStyleSheet(look + "border-radius: 6px; padding: 8px 14px;")

    def error(self, text):
        self.say(text, True)

    # ------------------------------------------------------------------------------------------ pages
    def on_flight(self):
        return self.pages.currentIndex() == 0

    def show_flight(self):
        self.log_page.leave()
        self.pages.setCurrentIndex(0)
        self.setFocus()

    def show_log(self):
        """The sticks do not work on the log page, so a drone flown by stick stops first; a path in progress goes on."""
        self.drop_keys()
        for p in (self.pad_l, self.pad_r):
            p.release()
        if self.cmd[1] == core.MODE_STICKS and self.flying():
            self.hold()
        self.pages.setCurrentIndex(1)
        self.log_page.open()

    def on_theme(self, light):
        """Changes the colours of the whole window; the texts that carry a colour of their own are written again."""
        self.save_setting("light", light)
        old = w.C_WARN_TEXT, w.C_BAD_TEXT
        w.set_theme(light)
        self.setStyleSheet(style())
        self.style_toast()
        for lab in (self.route_info, self.traj_info):
            lab.setText(lab.text().replace(old[0], w.C_WARN_TEXT).replace(old[1], w.C_BAD_TEXT))
        for box in self.par.values():
            box.setProperty("out", None)
        self.log_page.restyle()
        self.place()

    def on_gz_window(self, on):
        self.save_setting("cua_so_gz", on)
        if self.gz is not None and self.gz.state in (gcs_gazebo.STARTING, gcs_gazebo.RUNNING):
            self.say("Cửa sổ Gazebo sẽ đổi ở lần khởi động Gazebo tiếp theo.")

    def on_takeoff_height(self, h):
        self.save_setting("h_takeoff", h)
        if self.scene.wps and self.scene.wps[0][3] == core.WP_TAKEOFF and self.scene.wps[0][2] != h:
            self.scene.wps[0][2] = h
            self.wps_changed()

    def on_joystick(self, on):
        self.save_setting("joystick", on)
        self.drop_keys()
        for p in (self.pad_l, self.pad_r):
            p.release()
        if not on and self.cmd[1] == core.MODE_STICKS and self.flying():
            self.hold()
        self.place()
        self.say("Đã bật joystick." if on else "Đã tắt joystick, cần ảo và phím điều khiển không còn tác dụng.")

    def save_setting(self, key, value):
        self.cfg.set(key, value)
        self.path_key = None
        self.save_config()

    def save_config(self):
        try:
            self.cfg.save()
        except OSError as exc:
            self.error(f"Không ghi được {CONFIG_FILE.name}: {exc}")

    def wiring_error(self):
        """Text of a wrong connection to the Simulink model, "" when it is right (flying with it would send wrong torques to PX4)."""
        d = self.diag
        if d.get("bad_torque", 0) > 0 or d.get("torque_pubs", 0) > 1:
            return "Có khối khác cũng đang gửi vào /simulink/torque_cmd. Kiểm tra topic của khối Publish trong PUB gcs_state. KHÔNG ARM."
        if d.get("torque_pubs", 0) == 1 and d.get("state_pubs", 0) == 0:
            return "Simulink đang chạy nhưng không có khối nào gửi /simulink/gcs_state. Kiểm tra PUB gcs_state."
        if self.fresh("state") and self.state is None:
            return "Khối GCS Controller trong model Simulink là bản cũ, không khớp với app này. Cần thay nội dung khối và để PUB gcs_state gửi 40 số."
        return ""

    def payload_note(self):
        """(text, colour, flight allowed) that tells whether Simulink and Gazebo use the payload typed in the toolbar."""
        if self.link.demo:
            return "", w.C_OK, True
        try:
            m = APPLIED_FILE.stat().st_mtime
        except OSError:
            m = None
        if m != self.applied_mtime:
            self.applied, self.applied_mtime = read_json(APPLIED_FILE) if m else {}, m
        a, running = self.applied, self.fresh("state") or self.fresh("tcn_in")
        if not self.payload_applied():
            return ("Cần chạy lại Simulink" if running else "Cần chạy Simulink"), w.C_WARN, not running
        px4 = self.diag.get("px4_start", 0) if self.linked() else 0
        if px4 and px4 < a.get("changed", 0) - PX4_CLOCK_TOL_S:
            return "Cần mở lại Gazebo", w.C_WARN, False
        return "Đã áp dụng", w.C_OK, True

    def payload_applied(self):
        """True when the last run of Simulink wrote the payload typed in the toolbar into model.sdf."""
        a = self.applied                                                         # read again by payload_note when the file changes
        return all(isinstance(a.get(k), (int, float)) and abs(a[k] - self.set[k]) < 1e-6 for k in self.par)

    def linked(self):
        return time.monotonic() - self.pkt_wall < FRESH_S

    def fresh(self, name):
        return name in self.data and time.monotonic() - self.pkt_wall + self.age.get(name, 1e9) < FRESH_S

    @property
    def state(self):
        if not self.fresh("state") or len(self.data["state"]) < core.N_STATE or round(self.data["state"][core.N_STATE - 1]) not in core.CHART_USABLE:
            return None
        return np.array(self.data["state"])

    def rope(self):
        s = self.state
        if s is not None:
            return float(s[11])
        return float(self.data["tcn_in"][TCN_IN_ROPE]) if self.fresh("tcn_in") else self.set["L"]

    def kin(self):
        """Kinematic elements of a command, and the same after the limits of the running Simulink model."""
        s, a = self.state, self.applied
        raw = [self.set[k] for k in ("v_xy", "a_xy", "v_z", "a_z", "jerk")]
        lim = dict(core.DEFAULT_LIM, a_max=max(3.0, max(raw[1], self.set["stick_acc"]) / core.A_FRACTION), az_max=max(3.0, raw[3] / core.A_FRACTION))
        if s is not None:
            lim["a_max"] = s[29] / core.A_FRACTION
            lim["az_max"] = a.get("a_max_z", lim["az_max"]) if not self.link.demo else lim["az_max"]
        c = np.zeros(core.N_CMD)
        c[core.I_KIN:core.I_KIN + 5] = raw
        return raw, core.kinematics(c, lim)

    def armed(self):
        return self.fresh("armed") and self.data["armed"][0] > 0.5

    def st(self):
        s = self.state
        return None if s is None else int(s[0])

    def flying(self):
        """True when a flight command can be executed."""
        return self.st() not in (None, core.ST_DISARMED, core.ST_TAKEOFF)

    def base(self):
        """Position from which the next path starts, and the centre of the flight area."""
        s, sc = self.state, self.scene
        if s is not None and s[0] > 0:
            p, xy0 = s[4:7].copy(), s[18:20].copy()
        else:
            p, xy0 = sc.pos.copy(), sc.fence_c.copy()
        if not self.flying():
            p[2] = sc.z0 - max(self.h_takeoff.value(), self.rope() + core.TAKEOFF_CLEAR)
        return p, xy0

    # ------------------------------------------------------------------------------------------ commands
    def command(self, mode, code=0, params=(), label="", points=(), step=False):
        """step = True: next part of the route being flown; any other command ends that route."""
        if not step:
            self.mission = []
        self.cmd_id += 1
        c = np.zeros(core.N_CMD)
        c[1], c[2], c[3] = mode, self.cmd_id, code
        c[4:4 + len(params)] = params
        c[core.I_KIN:core.I_KIN + 5] = self.kin()[0]
        if mode in (core.MODE_ROUTE, core.MODE_TRAJ) and self.nose():
            c[core.I_NOSE], c[core.I_NOSE_RATE] = 1, self.nose()[1]
        if mode == core.MODE_ROUTE:
            c[core.I_NWP] = len(points)
            c[core.I_WP:core.I_WP + 3 * len(points)] = np.array(points, dtype=float).ravel()
        self.cmd = c
        self.sent_at[self.cmd_id] = label
        self.journal.write(f"Gửi: {label}")

    def slide_for(self, action, title):
        self.slide_armed = self.armed()
        self.h_takeoff.setVisible(action == "takeoff" or action in ("route", "traj") and not self.flying())
        self.slide.ask(action, title)
        self.place()

    def on_slide(self, action):
        self.place()
        {"takeoff": self.takeoff, "land": self.land, "route": self.start_route, "traj": self.start_traj, "sim_stop": lambda: self.sim.stop(), "gz_stop": lambda: self.gz.stop()}[action]()

    def takeoff_block(self):
        """Reason why take-off is not possible now, "" when it is."""
        if self.gz is not None and self.gz.state != gcs_gazebo.RUNNING and not self.fresh("pos"):
            return "Gazebo chưa chạy, không ARM được."
        if not self.fresh("pos"):
            return "Chưa có dữ liệu vị trí từ PX4, không ARM được."
        if self.wiring_error():
            return self.wiring_error()
        if self.st() is None:
            return "Simulink chưa trả lời, không ARM được."
        if self.armed():
            return "PX4 đã ARM rồi."
        text, _, ok = self.payload_note()
        return "" if ok else text + ": thông số tải trên thanh công cụ khác với thông số đang chạy."

    def ask_takeoff(self):
        why = self.takeoff_block()
        self.error(why) if why else self.slide_for("takeoff", "Cất cánh lên")

    def takeoff(self, step=False):
        why = self.takeoff_block()
        if why:
            self.mission = []
            return self.error(why)
        h = max(self.h_takeoff.value(), self.rope() + core.TAKEOFF_CLEAR)
        self.h_takeoff.setValue(h)
        self.command(core.MODE_TAKEOFF, 0, (0, 0, h), f"cất cánh lên {h:.1f} m", step=step)
        self.scene.trail.clear()
        self.arm_at = time.monotonic() + ARM_DELAY_S

    def hold(self):
        self.command(core.MODE_HOLD, label="dừng và giữ vị trí")

    def land(self):
        self.command(core.MODE_LAND, label="hạ cánh")

    # ------------------------------------------------------------------------------------------ [take-off] -> route or trajectory -> [landing]
    def kinds(self):
        return [wp[3] for wp in self.scene.wps]

    def route_points(self):
        """Points to fly to, [x, y, height]; the landing point is the last one."""
        return [wp[:3] for wp in self.scene.wps if wp[3] != core.WP_TAKEOFF]

    def route_title(self):
        a, b = not self.flying(), core.WP_LAND in self.kinds()
        return "Cất cánh, bay và hạ cánh" if a and b else "Cất cánh và bay lộ trình" if a else "Bay lộ trình rồi hạ cánh" if b else "Bay lộ trình"

    def traj_title(self):
        return "Bay quỹ đạo từ vị trí hiện tại" if self.flying() else "Cất cánh và bay quỹ đạo"

    def reject_text(self, kind):
        """Why the planned route or trajectory cannot be flown, "" when it can."""
        code = (self.shape if kind == "traj" else self.route)["reject"]
        if not code:
            return ""
        if kind == "route" and not self.route_points():
            return "chưa có điểm bay nào, chuột phải lên bản đồ để đặt điểm"
        if kind == "route" and code == 2:
            return "các điểm trùng với vị trí của drone, cần thêm ít nhất một điểm ở chỗ khác"
        return core.REJECT_TEXT[code]

    def fly_block(self, kind):
        """Reason why the route or trajectory cannot start now, "" when it can. The two buttons are never locked, a click shows this text."""
        st = self.st()
        if self.arm_at is not None or self.arm_deadline is not None:
            return "Đang chờ PX4 trả lời lệnh ARM."
        if self.armed() and st == core.ST_TAKEOFF:
            return "Drone đang cất cánh, chờ lên đủ độ cao."
        if st == core.ST_LAND:
            return "Drone đang hạ cánh."
        why = self.reject_text(kind)
        if why:
            return f"Không bay được: {why}."
        return "" if self.flying() else self.takeoff_block()

    def go(self, kind):
        """Button of the panel: the slide confirms everything that takes off or lands, a path flown from the air and ending in the air starts at once."""
        self.update_preview(new=True, panel=kind, draw=not self.on_the_way())       # not confirmed yet: the path being flown stays on the map
        why = self.fly_block(kind)
        if why:
            return self.error(why)
        start, title = (self.start_traj, self.traj_title()) if kind == "traj" else (self.start_route, self.route_title())
        start() if self.flying() and (kind == "traj" or core.WP_LAND not in self.kinds()) else self.slide_for(kind, title)

    def start_steps(self, steps, text):
        """Flies the steps one after the other; on the ground the take-off is put in front of them."""
        self.on_path, self.step = None, -1
        self.journal.write(f"Bắt đầu: {text}")
        self.mission = steps if self.flying() else [("takeoff",)] + steps
        self.next_step()

    def start_route(self):
        self.update_preview(new=True, panel="route")
        why = self.fly_block("route")
        if why:
            return self.error(why)
        z0 = self.scene.z0
        if self.set["bay_muot"] > 0.5:
            steps = [("route", self.route_points())]
        else:
            steps = [("route", [[float(x), float(y), float(z0 - z)]]) for x, y, z in self.route["P"][1:]]
        if core.WP_LAND in self.kinds():
            steps.append(("land",))
        self.start_steps(steps, f"{self.route_title().lower()}, {len(self.route_points())} điểm, {'bay mượt' if self.set['bay_muot'] > 0.5 else 'bay bám'}")

    def start_traj(self):
        self.update_preview(new=True, panel="traj")
        why = self.fly_block("traj")
        if why:
            return self.error(why)
        A, B, H, n, psi = self.traj_params()
        name = self.traj.currentText()
        self.start_steps([("traj", self.traj.currentData(), (A, B, H, 0, 0, n, psi), name)], f"{self.traj_title().lower()}, {name}")

    def legs(self):
        """(number of the route step being flown, number of route steps)"""
        return sum(q[0] == "route" for q in self.mission[:self.step + 1]), sum(q[0] == "route" for q in self.mission)

    def next_step(self):
        self.step += 1
        self.step_at, self.rest_at = time.monotonic(), None
        if self.step >= len(self.mission):
            name = "quỹ đạo" if self.mission[-1][0] == "traj" else "lộ trình"
            self.mission = []
            return self.say(f"Đã bay xong {name}, đang giữ vị trí.")
        q = self.mission[self.step]
        if q[0] == "takeoff":
            self.takeoff(step=True)
        elif q[0] == "land":
            self.command(core.MODE_LAND, label="hạ cánh tại điểm hạ cánh")            # last step: the block descends and ends the flight on its own
        elif q[0] == "traj":
            self.command(core.MODE_TRAJ, q[1], q[2], f"quỹ đạo {q[3]}", step=True)
        else:
            k, n = self.legs()
            self.command(core.MODE_ROUTE, label=f"chặng {k}/{n}" if n > 1 else f"lộ trình {len(q[1])} điểm", points=q[1], step=True)

    def end_route(self, why):
        name = "quỹ đạo" if self.mission[-1][0] == "traj" else "lộ trình"
        self.mission = []
        self.error(f"Dừng {name}: {why}.")

    def run_route(self, s, now):
        """Sends the next step when the present one has ended where it should; a broken link or a refused step ends the route, the drone then holds its position."""
        if not self.mission:
            return
        kind, st = self.mission[self.step][0], self.st()
        if kind == "takeoff" and st in (None, core.ST_DISARMED, core.ST_TAKEOFF):
            return                                                                 # a failed ARM ends the route in on_arm_info / update_status
        if s is None or s[2] < 0.5:
            return self.end_route("mất liên lạc với Simulink")
        if kind == "takeoff":
            if st == core.ST_HOLD:
                self.rest_at = self.rest_at or now
                if now - self.rest_at >= TAKEOFF_SETTLE_S:
                    self.next_step()
            return
        if s[1] != self.cmd_id:
            return self.end_route("Simulink không xác nhận lệnh") if now - self.step_at > STEP_ACK_S else None
        if s[3]:
            self.mission = []                                                      # update_status shows the reason
        elif kind == "traj":
            if st == core.ST_HOLD and not s[16]:
                self.next_step()
        elif st == core.ST_HOLD and not s[16]:
            x, y, h = self.mission[self.step][1][-1]
            if np.linalg.norm(s[4:7] - np.array([x, y, s[10] - min(max(h, s[12]), core.H_MAX)])) > ARRIVED_M:
                return self.end_route("drone chưa tới điểm của chặng này")
            self.rest_at = self.rest_at or now
            if self.step + 1 >= len(self.mission) or self.mission[self.step + 1][0] != "land" or now - self.rest_at >= LAND_SETTLE_S:
                self.next_step()

    def show_route_mode(self):
        smooth = self.set["bay_muot"] > 0.5
        for k, b in self.b_mode.items():
            b.setChecked(k == smooth)

    def on_route_mode(self, smooth):
        self.save_setting("bay_muot", smooth)
        self.show_route_mode()

    def traj_params(self):
        return self.tA.value(), self.tB.value(), self.tH.value(), self.tn.value(), math.radians(self.tpsi.value())

    def on_sim_button(self):
        if self.sim.state == gcs_sim.RUNNING:
            return self.slide_for("sim_stop", "Dừng Simulink khi ĐANG BAY" if self.armed() else "Dừng Simulink, lưu log")
        if self.sim.state != gcs_sim.OFF:
            return self.say(gcs_sim.STATE_TEXT[self.sim.state])
        if self.fresh("state") or self.fresh("tcn_in"):
            return self.error("Simulink đang chạy ở nơi khác (cửa sổ MATLAB). Dừng nó trước rồi mới chạy ngầm.")
        self.sim.start()

    def on_gz_button(self):
        """PX4 and Gazebo are one program here: PX4 starts Gazebo and both end together."""
        if self.gz.state in (gcs_gazebo.RUNNING, gcs_gazebo.STARTING):
            return self.slide_for("gz_stop", "Tắt Gazebo khi ĐANG BAY") if self.armed() and self.flying() else self.gz.stop()
        if self.gz.state == gcs_gazebo.STOPPING:
            return self.say("Gazebo đang tắt.")
        if not self.payload_applied():
            return self.error("Thông số tải chưa được ghi vào Gazebo. Bấm Chạy Simulink trước, đợi Simulink chạy rồi mới mở Gazebo.")
        self.gz.start(self.sw_gz.isChecked())
        self.say("Đang khởi động PX4 + Gazebo" + (", có cửa sổ 3D." if self.sw_gz.isChecked() else ", chạy ngầm."))

    # ------------------------------------------------------------------------------------------ waypoints
    def on_map_menu(self, x, y, i, pos):
        wps = self.scene.wps
        if i < 0 and len(wps) >= core.WP_MAX:
            return self.say(f"Lộ trình có tối đa {core.WP_MAX} điểm.")
        kinds, low = self.kinds(), self.rope() + core.ROPE_CLEAR
        kind = kinds[i] if i >= 0 else core.WP
        h = wps[i][2] if i >= 0 else wps[-1][2] if wps else round(self.scene.z0 - self.base()[0][2], 1)
        if i >= 0:
            x, y = wps[i][:2]
        here = (x, y, h, low)
        start = (*self.scene.pos[:2], self.h_takeoff.value(), self.rope() + core.TAKEOFF_CLEAR)
        blocked = {k: f"Lộ trình đã có điểm {core.KIND_NAMES[k].lower()}." for k in (core.WP_TAKEOFF, core.WP_LAND) if k in kinds and k != kind}
        if self.armed() and kind != core.WP_TAKEOFF:
            blocked[core.WP_TAKEOFF] = "Drone đang bay, không đặt điểm cất cánh được."
        name = f"Điểm {kinds[:i + 1].count(core.WP)}" if kind == core.WP else core.KIND_NAMES[kind]
        self.editor.open(i, name if i >= 0 else "Đặt điểm mới", kind, {core.WP: here, core.WP_TAKEOFF: start, core.WP_LAND: here}, blocked, pos)

    def on_wp_edit(self, i, x, y, h, kind):
        """The take-off point stays the first and the landing point the last one of the list."""
        wps = self.scene.wps
        if i >= len(wps):
            return
        old = wps[i][3] if i >= 0 else None
        if kind == core.WP_TAKEOFF:
            x, y = (float(v) for v in self.scene.pos[:2])
            self.h_takeoff.setValue(h)
        if kind == old:
            wps[i] = [x, y, h, kind]
        else:
            if i >= 0:
                del wps[i]
            end = len(wps) - (bool(wps) and wps[-1][3] == core.WP_LAND)
            wps.insert(0 if kind == core.WP_TAKEOFF else len(wps) if kind == core.WP_LAND else end, [x, y, h, kind])
        self.wps_changed()
        if self.panel() != "route":
            self.show_panel("route")

    def on_wp_moved(self, i, x, y):
        if i < len(self.scene.wps) and self.scene.wps[i][3] != core.WP_TAKEOFF:
            self.scene.wps[i][:2] = [round(x, 1), round(y, 1)]
            self.wps_changed()

    def remove_wp(self, i):
        if 0 <= i < len(self.scene.wps):
            del self.scene.wps[i]
            self.wps_changed()

    def clear_wps(self):
        self.scene.wps.clear()
        self.wps_changed()

    def wps_changed(self):
        self.path_key = None
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.scene.wps))
        kinds = self.kinds()
        self.table.setVerticalHeaderLabels([{core.WP_TAKEOFF: "Cất", core.WP_LAND: "Hạ"}.get(k, str(kinds[:r + 1].count(core.WP))) for r, k in enumerate(kinds)])
        for r, wp in enumerate(self.scene.wps):
            for c, x in enumerate(wp[:3]):
                item = QTableWidgetItem(f"{x:.1f}")
                item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(r, c, item)
        self.table.blockSignals(False)

    def on_table(self, r, c):
        try:
            x = float(self.table.item(r, c).text().replace(",", "."))
            if not math.isfinite(x):
                raise ValueError
            start = self.scene.wps[r][3] == core.WP_TAKEOFF
            if c == 2:
                self.scene.wps[r][2] = min(max(x, self.rope() + (core.TAKEOFF_CLEAR if start else core.ROPE_CLEAR)), core.H_MAX)
                if start:
                    self.h_takeoff.setValue(self.scene.wps[r][2])
            elif not start:                                                        # the drone takes off where it stands
                self.scene.wps[r][c] = x
        except (ValueError, IndexError):
            pass
        self.wps_changed()

    # ------------------------------------------------------------------------------------------ virtual sticks
    KEYS = {Qt.Key_Up: ("r", 1, 1), Qt.Key_Down: ("r", 1, -1), Qt.Key_Left: ("r", 0, -1), Qt.Key_Right: ("r", 0, 1),
            Qt.Key_W: ("l", 1, 1), Qt.Key_S: ("l", 1, -1), Qt.Key_PageUp: ("l", 1, 1), Qt.Key_PageDown: ("l", 1, -1),
            Qt.Key_A: ("l", 0, -1), Qt.Key_D: ("l", 0, 1)}

    def apply_keys(self):
        """Stick deflection = sum of the keys held now, so the stick is centred as soon as no key is held."""
        for name, pad in (("l", self.pad_l), ("r", self.pad_r)):
            k = np.zeros(2)
            for q, i, sgn in self.keys_down:
                if q == name:
                    k[i] += sgn * self.set["key_stick"]
            if not np.array_equal(k, pad.keys):
                pad.keys = k
                pad.update()

    def drop_keys(self, pad=None):
        self.keys_down = {k: v for k, v in self.keys_down.items() if pad is not None and k[0] != pad}
        self.apply_keys()

    def check_keys(self):
        """Release keys whose key-up event never arrived (a Vietnamese typing tool may swallow it)."""
        now = time.monotonic()
        for k, (t, vk) in list(self.keys_down.items()):
            if now - t > KEY_LOST_S and sys.platform == "win32" and vk and not ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000:
                del self.keys_down[k]
        self.apply_keys()

    def _key(self, e, on):
        if not self.sw_joy.isChecked() or not self.on_flight():
            return False
        k = self.KEYS.get(e.key())
        if k is None:                                          # the typing tool may turn the key-up of W into another letter: compare the physical key
            k = next((q for q, (_, vk) in self.keys_down.items() if vk and vk == e.nativeVirtualKey()), None)
        if k is None:
            return False
        if on:
            self.keys_down[k] = [time.monotonic(), e.nativeVirtualKey()]
        elif not e.isAutoRepeat():
            self.keys_down.pop(k, None)
        self.apply_keys()
        return True

    def keyPressEvent(self, e):
        self._key(e, True) or super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        self._key(e, False) or super().keyReleaseEvent(e)

    def changeEvent(self, e):                                  # another window took the focus: a key release would be missed
        if e.type() == e.ActivationChange and not self.isActiveWindow() and hasattr(self, "pad_r"):
            self.drop_keys()
            for p in (self.pad_l, self.pad_r):
                p.release()
        super().changeEvent(e)

    def start_push(self, now):
        """The model of the stick shaper starts from the present set-point speed and from the swing the payload has now."""
        self.shaper.start(self.state[7:9], now, *self.swing)

    def transmit(self):
        now = time.monotonic()
        self.check_keys()
        r, l, s = self.pad_r.value(), self.pad_l.value(), self.state
        if (np.any(r) or np.any(l)) and self.cmd[1] != core.MODE_STICKS and self.flying() and self.st() != core.ST_LAND:
            self.start_push(now)
            self.command(core.MODE_STICKS, label="bay bằng cần")       # any movement of a stick takes over
        self.seq += 1
        self.cmd[0] = self.seq
        self.cmd[core.I_KIN:core.I_KIN + 5] = raw = self.kin()[0]
        if self.cmd[1] == core.MODE_STICKS:
            self.cmd[core.I_KIN:core.I_KIN + 2] = NO_LIMIT              # the shaper limits speed and acceleration, a second limit would spoil its result
            yaw, a_cap = (0.0, self.set["stick_acc"]) if s is None else (float(s[30]), float(s[29]))
            cy, sy = math.cos(yaw), math.sin(yaw)
            want = np.array([cy * r[1] - sy * r[0], sy * r[1] + cy * r[0]]) * self.set["stick_v"]
            if s is not None and np.any(want) and self.shaper.at_rest():
                self.start_push(now)
            vn, ve = self.shaper.step(want, min(self.set["stick_acc"], a_cap), raw[4], self.rope(), self.set["stick_swing"], now)
            self.cmd[4:8] = [cy * vn + sy * ve, -sy * vn + cy * ve, l[1] * raw[2], l[0] * math.radians(self.set["yaw_rate"])]
            if s is not None and not self.link.demo and self.flying():
                v = self.data["vel"] if self.fresh("vel") else (math.nan, math.nan)
                self.journal.sticks((now, s[17], *r, *want, *self.cmd[4:6], *s[7:9], *v[:2], *self.shaper.th))
        self.link.send(self.cmd)
        if self.arm_at is not None and now >= self.arm_at:
            self.arm_at, self.arm_deadline = None, now + ARM_WAIT_S
            self.arm_n += 1
            self.link.arm(self.arm_n)
            self.say("Gửi lệnh ARM cho PX4.")

    def on_traj(self):
        code = self.traj.currentData()
        for s, x in zip((self.tA, self.tB, self.tH, self.tn), self.cfg.traj[code]):
            s.blockSignals(True)
            s.setValue(x)
            s.blockSignals(False)
        self.tH.setEnabled(code in core.TRAJ_USES_HEIGHT)
        self.traj_labels["A"].setText("Bán kính trước sau" if code >= 3 else "Biên độ trước sau")
        self.traj_labels["B"].setText("Bán kính trái phải" if code >= 3 else "Biên độ trái phải")

    def on_traj_size(self):
        self.cfg.traj[self.traj.currentData()] = tuple(round(s.value(), 2) for s in (self.tA, self.tB, self.tH, self.tn))
        self.save_config()

    # ------------------------------------------------------------------------------------------ telemetry and drawing
    def refresh(self):
        now = time.monotonic()
        pkt = self.link.poll()
        if pkt:
            self.data, self.age, self.pkt_wall = pkt.get("data", {}), pkt.get("age", {}), now
            self.diag = pkt.get("diag", {})
            self.on_arm_info(pkt.get("arm", {}))
        dt, self.last_t = now - self.last_t, now
        s, sc = self.state, self.scene
        sc.valid = self.fresh("pos")
        sc.rope = self.rope()
        if sc.valid:
            sc.pos = np.array(self.data["pos"])
            if self.fresh("att"):
                sc.att = np.array(self.data["att"])
            if s is not None and s[0] > 0:
                sc.z0, sc.fence_c = float(s[10]), s[18:20].copy()
            elif not self.armed():
                sc.z0, sc.fence_c = float(sc.pos[2]), sc.pos[:2].copy()
                if sc.wps and sc.wps[0][3] == core.WP_TAKEOFF and np.linalg.norm(sc.pos[:2] - sc.wps[0][:2]) > FOLLOW_M:
                    sc.wps[0][:2] = [float(x) for x in sc.pos[:2]]
                    self.wps_changed()
            sc.sp = s[4:7] if s is not None and s[0] > 0 else None
            if self.armed() and (not sc.trail or np.linalg.norm(sc.pos - sc.trail[-1]) > 0.1):
                sc.trail.append(sc.pos.copy())
        self.update_tcn(now, dt)
        while not self.tiles.messages.empty():
            self.say(self.tiles.messages.get())
        self.update_preview()
        self.update_status(s, now)
        self.run_route(s, now)
        if self.toast_until and now > self.toast_until:
            self.toast_until = 0.0
            self.toast.hide()
        if self.on_flight():
            for x in (self.map, self.v3, self.instr):
                x.update()

    def on_arm_info(self, a):
        if a.get("n") == self.arm_n and a != self.arm_info:
            self.arm_info = dict(a)
            text = a.get("text", "")
            if text == "RUNNING":
                return
            lines = text.split("\n")
            self.arm_deadline = None
            ok = lines[-1].strip() == "ARMED"
            self.mission = self.mission if ok else []
            self.say("PX4 đã ARM." if ok else "PX4 KHÔNG ARM. Trả lời: " + " | ".join(lines), not ok)

    def update_tcn(self, now, dt):
        sc, d = self.scene, self.data
        free = self.armed() and sc.height() > sc.rope
        L, est, ref = sc.rope, None, None
        cy, sy = math.cos(sc.att[2]), math.sin(sc.att[2])
        R = w.rot_body_to_ned(*sc.att)
        self.swing = None, None
        if self.fresh("tcn_out") and d["tcn_out"][TCN_OUT_VALID] > 0.5:
            al, be = d["tcn_out"][3:5]                                             # rod direction in the heading frame
            e = np.array([math.cos(al) * math.sin(be), -math.sin(al), math.cos(al) * math.cos(be)])
            sc.payload_tcn = L * np.array([cy * e[0] - sy * e[1], sy * e[0] + cy * e[1], e[2]])
            da, db = (d["tcn_out"][i] for i in TCN_OUT_RATE)
            if free:
                self.swing = np.arcsin(np.clip(sc.payload_tcn[:2] / L, -1, 1)), np.array([cy * db + sy * da, sy * db - cy * da])
            eb = R.T @ (sc.payload_tcn / L)                                        # to the joint angles, for a fair comparison
            est = (math.degrees(math.atan2(-eb[1], eb[2])), math.degrees(math.asin(max(-1, min(1, eb[0])))))
        else:
            sc.payload_tcn = None
        if self.fresh("joint"):
            a, b = d["joint"][:2]
            sc.payload_ref = L * (R @ np.array([math.sin(b), -math.sin(a) * math.cos(b), math.cos(a) * math.cos(b)]))
            ref = (math.degrees(a), math.degrees(b))
        else:
            sc.payload_ref = None
        if free:
            nan = (math.nan, math.nan)
            for i, ch in enumerate((self.ch_a, self.ch_b)):
                ch.add(now, (est or nan)[i], (ref or nan)[i])
                ch.update()
        live = self.armed() and self.fresh("torque") and self.fresh("tcn_in")
        if live:
            smc = np.array([d["tcn_in"][i] for i in TCN_IN_TAU])
            tcn = np.array(d["torque"][:2]) * TAU_XY_MAX - smc                     # torque sent to PX4 minus the SMC part = part added by the TCN
            self.tau += (np.array([tcn, smc]) - self.tau) * min(1.0, dt / TORQUE_TAU_S)
        else:
            self.tau[:] = 0
        self.bars.tcn, self.bars.smc, self.bars.live = self.tau[0], self.tau[1], live
        self.bars.update()
        if free and self.fresh("hook"):
            r = np.array(d["hook"][:2])
            self.hook.r = r if self.hook.r is None else self.hook.r + (r - self.hook.r) * min(1.0, dt / TORQUE_TAU_S)
        else:
            self.hook.r = None
        self.hook.update()

    def point_ahead(self):
        """Index of the waypoint the drone flies to: position along the drawn path compared with the places of the waypoints on it."""
        P, wps = self.scene.preview, self.route_points()
        if P is None or not wps:
            return None
        if self.on_path is None:
            i, self.on_path = 0, []
            for x, y, h in wps:                                                    # every waypoint lies on the path, in this order
                d = np.linalg.norm(P[i:] - np.array([x, y, self.scene.z0 - h]), axis=1)
                near = np.nonzero(d <= d.min() + 0.5)[0]
                i += int(near[0])
                self.on_path.append(i)
            self.path_i = 0
        ahead = P[self.path_i:self.path_i + PATH_SEARCH]
        self.path_i += int(np.argmin(np.linalg.norm(ahead - self.state[4:7], axis=1)))
        return next((i for i, k in enumerate(self.on_path) if k > self.path_i), len(self.on_path) - 1) + self.kinds().count(core.WP_TAKEOFF)

    def on_the_way(self):
        return self.st() in (core.ST_ROUTE, core.ST_TRAJ, core.ST_BRAKE) or bool(self.mission)

    def update_preview(self, new=False, panel=None, draw=True):
        """new = True: also while a path is being flown (another one is about to start). panel = plan to draw, None = the open panel."""
        sc, st, panel = self.scene, self.st(), panel or self.panel()
        sc.wp_active = self.point_ahead() if st == core.ST_ROUTE else None
        if self.on_the_way() and not new:
            return                                                                   # keep the path being flown on the map
        p, xy0 = self.base()
        kin, rope = self.kin()[1], self.rope()
        moving = self.fresh("vel") and np.linalg.norm(self.data["vel"]) > 0.5
        straight, wps = self.set["bay_muot"] < 0.5, self.route_points()
        nose = self.nose()
        key = (panel, self.flying(), nose and tuple(np.round(nose, 1)), tuple(np.round(p, 0 if moving else 1)), tuple(np.round(xy0, 1)), round(sc.z0, 1), tuple(kin), rope, self.traj.currentData(), self.traj_params())
        if key == self.path_key and not new:
            return
        self.path_key = key
        self.route = core.preview_route(wps, p, sc.z0, xy0, kin, rope, straight, nose) if wps else {"reject": 2}
        r = self.route
        if not wps:
            self.route_info.setText("Chưa có điểm bay nào.")
        elif r["reject"]:
            self.route_info.setText(f"<span style='color:{w.C_BAD_TEXT}'>Không bay được: {self.reject_text('route')}.</span>")
        else:
            stop = "" if not r["stops"] else " Dừng ngắn ở mỗi điểm rẽ." if straight else f" Dừng lại tại điểm {', '.join(map(str, r['stops']))} (góc rẽ gắt)."
            note = "" if self.flying() else f"<br>Cất cánh lên {sc.z0 - p[2]:.1f} m rồi mới bay."
            self.route_info.setText(unbroken(f"Dài {r['length']:.0f} m, bay {r['time']:.0f} s, nhanh nhất {r['v_peak']:.1f} m/s.{stop}{note}"))
        self.fit(self.panels["route"])
        if panel == "traj":
            A, B, H, n, psi = self.traj_params()
            r = self.shape = core.preview_shape(self.traj.currentData(), A, B, H, n, psi, p, sc.z0, xy0, kin, rope, nose)
            if r["reject"]:
                self.traj_info.setText(f"<span style='color:{w.C_BAD_TEXT}'>Không bay được: {core.REJECT_TEXT[r['reject']]}.</span>")
            else:
                self.traj_info.setText(unbroken(f"Dài {r['length']:.0f} m, bay {r['time']:.0f} s, nhanh nhất {r['v_peak']:.1f} m/s, trung bình {r['v_mean']:.1f} m/s. "
                                       f"Độ cao {r['h'][0]:.1f} đến {r['h'][1]:.1f} m." + ("" if self.flying() else f"<br>Cất cánh lên {sc.z0 - p[2]:.1f} m rồi mới bay.")))
            self.fit(self.panels["traj"])
        else:
            r = self.route
        if draw:
            sc.preview, sc.preview_ok = r.get("points"), not r["reject"]

    def update_kin_info(self):
        raw, kin = self.kin()
        t, s, acc = [], self.state, self.set["stick_acc"]
        if raw[1] > kin[1] + 1e-6 or raw[3] > kin[3] + 1e-6:
            t.append(f"<span style='color:{w.C_WARN_TEXT}'>Simulink đang chạy chỉ cho phép {kin[1]:.1f} m/s² ngang và {kin[3]:.1f} m/s² lên xuống. Chạy lại Simulink để dùng số mới.</span>")
        if s is not None and acc > s[29] + 1e-6:
            t.append(f"<span style='color:{w.C_WARN_TEXT}'>Cần lái đang bị giới hạn ở {s[29]:.1f} m/s² cho tới khi chạy lại Simulink.</span>")
        t.append("Tốc độ là mức tối đa. Drone tự bay chậm hơn khi đường bay ngắn hoặc cong.")
        v = self.set["stick_v"]
        t.append(f"Thả cần ở {v:.1f} m/s: drone cần khoảng {v * v / (2 * acc) + v * STOP_DELAY_S:.0f}\u00a0m để dừng êm.")
        text = unbroken("<br>".join(t))
        if text != self.kin_info.text():
            self.kin_info.setText(text)
            self.fit(self.panels["kin"])

    def update_status(self, s, now):
        sc = self.scene
        if self.sim is not None:
            while not self.sim.messages.empty():
                m = self.sim.messages.get()
                self.say(m, "LỖI" in m or "KHÔNG" in m)
            run = self.sim.state != gcs_sim.OFF
            if (self.b_sim.code == IC_STOP) != run:
                self.b_sim.code = IC_STOP if run else IC_RUN
            self.b_sim.label = {gcs_sim.OFF: "Chạy Sim", gcs_sim.RUNNING: "Dừng Sim"}.get(self.sim.state, "Đang chờ")
            self.b_sim.setToolTip(gcs_sim.STATE_TEXT[self.sim.state])
            self.b_sim.update()
        if self.gz is not None:
            while not self.gz.messages.empty():
                m = self.gz.messages.get()
                self.say(m, "LỖI" in m)
            text, level = self.gz.status()
            self.ic["gz"].set(text, (w.C_BAD, w.C_WARN, w.C_OK)[level])
            st = self.gz.state
            self.b_gz.code = IC_GZ if st == gcs_gazebo.OFF else IC_STOP
            self.b_gz.label = {gcs_gazebo.OFF: "Mở Gazebo", gcs_gazebo.STARTING: "Hủy mở", gcs_gazebo.STOPPING: "Đang tắt"}.get(st, "Tắt Gazebo")
            self.b_gz.setToolTip("Gazebo: " + text)
            self.b_gz.update()
        linked, ok, armed, st = self.linked(), self.fresh("pos"), self.armed(), self.st()
        self.ic["px4"].set("có dữ liệu" if ok else "chưa có dữ liệu", w.C_OK if ok else w.C_BAD)
        err = self.wiring_error() if linked else ""
        self.err_since = None if not err else self.err_since or now
        if err and now - self.err_since < WIRING_WAIT_S:                       # publishers of a new run are discovered one by one
            err = ""
        if err != self.last_err:
            self.last_err = err
            if err:
                self.error("LỖI NỐI DÂY: " + err)
        waiting = self.sim is not None and self.sim.state in (gcs_sim.BOOT, gcs_sim.STARTING, gcs_sim.STOPPING)
        if err:
            self.ic["sim"].set(err, w.C_BAD)
        elif s is None:
            self.ic["sim"].set(gcs_sim.STATE_TEXT[self.sim.state] if waiting else "chưa trả lời", w.C_WARN if waiting else w.C_BAD)
        else:
            self.ic["sim"].set("nhận lệnh tốt" if s[2] > 0.5 else "mất lệnh từ app, drone tự giữ vị trí", w.C_OK if s[2] > 0.5 else w.C_BAD)
        tcn = self.fresh("tcn_out")
        on = tcn and self.data["tcn_out"][9] > 0.5
        self.ic["tcn"].set("đang ước lượng" if on else "đã chạy, chờ ARM" if tcn else "chưa chạy", w.C_OK if on else w.C_WARN if tcn else w.C_BAD)

        name, col = (core.STATE_NAMES[st] if st else "Đã ARM"), w.C_TCN
        if st in (core.ST_TAKEOFF, core.ST_ROUTE, core.ST_TRAJ, core.ST_LAND):
            k, n = self.legs()
            name = "Đang quay mũi" if s[core.I_TURNING] else f"Bay bám {k}/{n}" if st == core.ST_ROUTE and n > 1 else name + f" {100 * s[13]:.0f}%"
        if not armed:
            ready = not self.takeoff_block()
            name, col = ("Sẵn sàng bay", w.C_OK) if ready else ("Chưa sẵn sàng", w.C_WARN) if linked else ("Chưa kết nối", w.C_BAD)
        if err:
            name, col = "Lỗi nối dây", w.C_BAD
        if self.link.demo:
            name += " (thử)"
        if (name, col) != getattr(self, "_mode", None):
            self._mode = (name, col)
            self.mode.setText(name)
            self.mode.setStyleSheet(f"background:{col}; color:white; padding:0 14px;")
        self.t_air = (self.t_air or now) if armed else None
        t = now - self.t_air if armed else 0.0
        self.airtime.setText(f"{int(t) // 60:02d}:{int(t) % 60:02d}" if armed else "")

        text, col, _ = self.payload_note()
        self.param_note.setText(text)
        self.param_note.setStyleSheet(f"color:{w.C_OK_TEXT if col == w.C_OK else w.C_WARN_TEXT};")
        for key, *_, trained in PAYLOAD:
            box = self.par[key]
            out = abs(self.set[key]) > trained + 1e-9
            if box.property("out") != out:
                box.setProperty("out", out)
                box.setStyleSheet(f"color:{w.C_WARN_TEXT};" if out else "")
            box.setEnabled(not armed)
        self.update_kin_info()

        if ok:
            v = np.array(self.data["vel"]) if self.fresh("vel") else np.zeros(3)
            far = math.hypot(*(sc.pos[:2] - sc.fence_c))
            cell = lambda a, b: f"<td style='padding:0 9px' align='center'><span style='color:{w.C_INK2}; font-size:8pt'>{a}</span><br><b style='font-size:12pt'>{b}</b></td>"
            self.telemetry.setText("<table><tr>" + cell("Độ cao (m)", f"{sc.height():.1f}") + cell("Tốc độ (m/s)", f"{math.hypot(v[0], v[1]):.1f}")
                                   + cell("Lên xuống (m/s)", f"{round(-v[2], 1) + 0.0:+.1f}") + "</tr><tr>"
                                   + cell("Cách H (m)", f"{far:.0f}") + cell("x (m)", f"{sc.pos[0]:.1f}") + cell("y (m)", f"{sc.pos[1]:.1f}") + "</tr></table>")
        else:
            self.telemetry.setText("Chưa có dữ liệu bay")
        if self.telemetry.sizeHint() != self.telemetry.size():
            self.place_telemetry()
        ok_nose = self.nose_ready()
        for b in self.nose_boxes:
            b.setEnabled(ok_nose)
            b.setToolTip("Bật: drone quay mũi về hướng sắp bay rồi mới đi, sau đó mũi luôn hướng theo đường bay.\nTắt: mũi giữ nguyên hướng suốt đường bay." if ok_nose
                         else "Khối GCS Controller trong Simulink là bản cũ, chưa quay mũi theo đường bay được.")
        fly = self.flying()
        self.b_takeoff.setEnabled(not armed and self.arm_at is None and self.arm_deadline is None)
        if self.arm_deadline is not None and now > self.arm_deadline:
            self.arm_deadline, self.mission = None, []
            self.error("Không nhận được trả lời của lệnh ARM.")
        can = fly and st != core.ST_LAND
        self.b_hold.setEnabled(fly)
        self.b_land.setEnabled(can)
        for b, title in ((self.b_route, self.route_title()), (self.b_traj, self.traj_title())):
            if b.text() != title:
                b.setText(title)
        self.b_del.setEnabled(bool(sc.wps))
        self.b_clear.setEnabled(bool(sc.wps))
        for p in (self.pad_l, self.pad_r):
            if p.isEnabled() != can:
                p.setEnabled(can)
                p.release()
        if not self.slide.isHidden() and (self.slide.action == "takeoff" and armed or self.slide.action == "land" and not can
                                          or self.slide.action in ("route", "traj") and armed != self.slide_armed):
            self.slide.hide()
            self.place()
        if s is not None:
            if s[3] and (self.last_reject, self.last_ack) != (s[3], s[1]):
                self.error(f"Simulink từ chối lệnh: {core.REJECT_TEXT.get(int(s[3]), 'không rõ lý do')}.")
            elif self.last_ack != s[1] and int(s[1]) in self.sent_at:
                self.say(f"Simulink đã nhận: {self.sent_at[int(s[1])]}.")
            if self.last_state is not None and st != self.last_state:
                self.path_key = None
                if st == core.ST_HOLD and not self.mission:
                    self.say("Đang giữ vị trí, sẵn sàng nhận lệnh.")
                elif st == core.ST_DISARMED:
                    self.mission = []
                    self.say("Đã kết thúc chuyến bay.")
                    self.cmd = np.zeros(core.N_CMD)
            self.last_ack, self.last_reject, self.last_state = s[1], s[3], st

    def closeEvent(self, e):
        if self.sim is not None and self.sim.thread is not None and not self.sim.closed.is_set():
            if self.sim.state == gcs_sim.RUNNING and self.armed() and QMessageBox.question(
                    self, "Đang bay", "Drone đang bay. Đóng app sẽ dừng Simulink và drone sẽ rơi. Vẫn đóng?") != QMessageBox.Yes:
                return e.ignore()
            self.say("Đang dừng Simulink, lưu log và tắt MATLAB ngầm...")
            self.setEnabled(False)
            self.sim.close()
            t0 = time.monotonic()
            while not self.sim.closed.is_set() and time.monotonic() - t0 < gcs_sim.CLOSE_TIMEOUT_S:
                QApplication.processEvents()
                time.sleep(0.02)
        if self.gz is not None:
            if self.gz.own or self.gz.job:
                self.say("Đang tắt PX4 + Gazebo...")
            self.setEnabled(False)
            self.gz.close()
            t0 = time.monotonic()
            while not self.gz.closed.is_set() and time.monotonic() - t0 < 2 * gcs_gazebo.STOP_TIMEOUT_S:
                QApplication.processEvents()
                time.sleep(0.02)
        self.log_page.leave()
        self.tiles.close()
        self.link.close()
        self.journal.close()
        super().closeEvent(e)


def run(cfg):
    if hasattr(Qt, "AA_EnableHighDpiScaling"):
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app = QApplication(sys.argv)
    win = Main(cfg)
    win.show()
    return app.exec_()
