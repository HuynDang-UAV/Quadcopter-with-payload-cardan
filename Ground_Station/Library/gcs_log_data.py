"""gcs_log_data.py  -  reads the flight logs of collect_log.m (csv + json), derives the signals of the log viewer and computes the summary numbers.
Same definitions as Display_3D_Trajectory_fixed.html and claude_tool/gcs_flight_report.py. No Qt here."""
import json
import re
from pathlib import Path

import numpy as np

# ============================== PARAMETERS ==============================
GROUND_ROWS, AIR_CLEAR_M = 20, 0.15              # ground level = median of the first rows; the payload hangs free above rope + clearance
TILT_LOST_DEG = 70.0                             # larger tilt in the air = the drone was lost
SETTLE_S = 10.0                                  # end of the take-off phase after the first set-point [s, Simulink clock]
MOVING_MPS = 0.5
SHARE_MIN_NM = 0.05                              # TCN share is given only when the torque of the axis is larger (RMS)
DEG = 180.0 / np.pi
STEM = re.compile(r"^\d{8}_\d{4}(_\d+)?$")
# ========================================================================

BLUE, ORANGE, GREEN, PURPLE = range(4)           # colour numbers, translated by the viewer
# column -> (factor, unit, quantity)
META = {}
for names, factor, unit, qty in (
        ("att_roll att_pitch att_yaw sp_roll sp_pitch sp_yaw pay_alpha pay_beta tcn_alpha tcn_beta est_alpha est_beta", DEG, "°", "Góc"),
        ("err_roll err_pitch est_err_alpha est_err_beta", DEG, "°", "Sai số"),
        ("rate_p rate_q rate_r pay_dalpha pay_dbeta tcn_dalpha tcn_dbeta est_dalpha est_dbeta", DEG, "°/s", "Tốc độ góc"),
        ("pos_x pos_y pos_z pos_sp_x pos_sp_y pos_sp_z", 1, "m", "Vị trí"), ("alt alt_sp", 1, "m", "Độ cao"), ("err_x err_y err_alt err_xy", 1, "m", "Sai số"),
        ("vel_x vel_y vel_z speed speed_xy", 1, "m/s", "Vận tốc"), ("acc_x acc_y acc_z tcn_a_N tcn_a_E", 1, "m/s²", "Gia tốc"),
        ("tau_x tau_y tau_z tau_total_x tau_total_y tau_total_z tau_c_x tau_c_y tcn_tau_x tcn_tau_y tcn_comp_x tcn_comp_y", 1, "N·m", "Moment"),
        ("u1N", 1, "N", "Lực đẩy"), ("mp_hat true_mp", 1, "kg", "Khối lượng"), ("true_l true_lx true_ly", 1, "m", "Chiều dài"),
        ("swing_deg est_swing_deg tilt_deg", 1, "°", "Góc"), ("tcn_gain tcn_valid", 1, "", "Hệ số"), ("clock_t tcn_t_in", 1, "s", "Thời gian")):
    META.update({n: (factor, unit, qty) for n in names.split()})

# group -> list of (title, [(column, label, colour number, dashed)], (true column, estimated column) or None)
GROUPS = {
    "Cảm biến ảo": [
        ("Góc lắc alpha", [("pay_alpha", "Cảm biến khớp", ORANGE, 0), ("est_alpha", "TCN", BLUE, 0)], ("pay_alpha", "est_alpha")),
        ("Góc lắc beta", [("pay_beta", "Cảm biến khớp", ORANGE, 0), ("est_beta", "TCN", BLUE, 0)], ("pay_beta", "est_beta")),
        ("Tốc độ góc lắc alpha", [("pay_dalpha", "Cảm biến khớp", ORANGE, 0), ("est_dalpha", "TCN", BLUE, 0)], ("pay_dalpha", "est_dalpha")),
        ("Tốc độ góc lắc beta", [("pay_dbeta", "Cảm biến khớp", ORANGE, 0), ("est_dbeta", "TCN", BLUE, 0)], ("pay_dbeta", "est_dbeta")),
        ("Góc lắc so với phương thẳng đứng", [("swing_deg", "Cảm biến khớp", ORANGE, 0), ("est_swing_deg", "TCN", BLUE, 0)], ("swing_deg", "est_swing_deg")),
        ("Sai số ước lượng góc lắc", [("est_err_alpha", "alpha", BLUE, 0), ("est_err_beta", "beta", ORANGE, 0)], None)],
    "Moment và TCN": [
        ("Moment trục roll", [("tau_total_x", "Tổng", ORANGE, 0), ("tau_x", "SMC", BLUE, 0), ("tcn_comp_x", "Phần bù TCN", GREEN, 0)], None),
        ("Moment trục pitch", [("tau_total_y", "Tổng", ORANGE, 0), ("tau_y", "SMC", BLUE, 0), ("tcn_comp_y", "Phần bù TCN", GREEN, 0)], None),
        ("Moment trục yaw", [("tau_total_z", "Tổng", ORANGE, 0)], None),
        ("Hệ số của cổng bù TCN (0 là tắt)", [("tcn_gain", "Hệ số", GREEN, 0)], None)],
    "Vị trí": [
        ("Vị trí theo hướng Bắc (x)", [("pos_x", "Thực tế", BLUE, 0), ("pos_sp_x", "Quỹ đạo đặt", ORANGE, 1)], None),
        ("Vị trí theo hướng Đông (y)", [("pos_y", "Thực tế", BLUE, 0), ("pos_sp_y", "Quỹ đạo đặt", ORANGE, 1)], None),
        ("Độ cao", [("alt", "Thực tế", BLUE, 0), ("alt_sp", "Quỹ đạo đặt", ORANGE, 1)], None)],
    "Sai số vị trí": [
        ("Sai số ngang", [("err_xy", "Khoảng cách tới điểm đặt", ORANGE, 0)], None),
        ("Sai số theo x và y", [("err_x", "x", BLUE, 0), ("err_y", "y", ORANGE, 0)], None),
        ("Sai số độ cao", [("err_alt", "Thực tế trừ đặt", PURPLE, 0)], None)],
    "Tư thế": [
        ("Góc roll", [("att_roll", "Thực tế", BLUE, 0), ("sp_roll", "Góc đặt", ORANGE, 1)], None),
        ("Góc pitch", [("att_pitch", "Thực tế", BLUE, 0), ("sp_pitch", "Góc đặt", ORANGE, 1)], None),
        ("Góc yaw", [("att_yaw", "Thực tế", BLUE, 0), ("sp_yaw", "Góc đặt", ORANGE, 1)], None),
        ("Sai số bám góc", [("err_roll", "roll", BLUE, 0), ("err_pitch", "pitch", ORANGE, 0)], None),
        ("Tốc độ góc thân", [("rate_p", "p", BLUE, 0), ("rate_q", "q", ORANGE, 0), ("rate_r", "r", GREEN, 0)], None)],
    "Vận tốc": [
        ("Tốc độ ngang", [("speed_xy", "Tốc độ", BLUE, 0)], None),
        ("Vận tốc theo ba trục", [("vel_x", "Bắc", BLUE, 0), ("vel_y", "Đông", ORANGE, 0), ("vel_z", "Xuống", GREEN, 0)], None),
        ("Gia tốc theo ba trục", [("acc_x", "Bắc", BLUE, 0), ("acc_y", "Đông", ORANGE, 0), ("acc_z", "Xuống", GREEN, 0)], None)],
    "Lực đẩy, tải": [
        ("Tổng lực đẩy", [("u1N", "Lực đẩy", BLUE, 0)], None),
        ("Khối lượng tải", [("mp_hat", "RLS ước lượng", BLUE, 0), ("true_mp", "Thật", ORANGE, 1)], None)],
}


def days(root):
    """Names of the day folders, newest first."""
    return sorted((p.name for p in Path(root).glob("[0-9]*") if p.is_dir() and any(p.glob("*.csv"))), reverse=True)


def flights(root, day):
    """[(csv path, dict of the json file)] of one day, newest first."""
    out = []
    for p in sorted(Path(root, day).glob("*.csv"), reverse=True):
        if STEM.match(p.stem):
            out.append((p, header(p)))
    return out


def header(csv):
    try:
        return json.loads(Path(csv).with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def scalar(params, key):
    x = params.get(key)
    return float(x) if isinstance(x, (int, float)) else float("nan")


def comp_on(params):
    c = params.get("tcn_comp_cfg")
    return bool(c and isinstance(c, list) and c[0] > 0.5)


def body_from_vertical(roll, pitch, x, y, z):
    """Vector of the yaw-free frame -> body frame (arrays)."""
    cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
    return cp * x - sp * z, sp * sr * x + cr * y + cp * sr * z, sp * cr * x - sr * y + cp * cr * z


def rms(x):
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x**2))) if x.size else float("nan")


class Flight:
    """col[name] = array in SI units; t starts at 0 [s, Simulink clock]; air = (first, last) sample with the payload hanging free or None."""

    def __init__(self, csv):
        import pandas as pd                                                   # slow import, only when a log is opened
        self.path, self.head = Path(csv), header(csv)
        self.par = self.head.get("params", {}) if isinstance(self.head.get("params"), dict) else {}
        d = pd.read_csv(csv)
        c = self.col = {n: d[n].to_numpy(float) for n in d.columns}
        for k in ("time", "pos_x", "pos_y", "pos_z"):
            if k not in c:
                raise ValueError(f"file không có cột {k}")
        if len(d) < 10:
            raise ValueError("file quá ngắn")
        self.t = c["time"] - c["time"][0]
        self.n = len(self.t)
        self._derive()
        self.rows = self._summary()

    def _derive(self):
        c, n, zero = self.col, self.n, np.zeros(self.n)
        live = np.flatnonzero(c["pos_z"] != 0)
        first = c["pos_z"][live[:GROUND_ROWS]] if live.size else zero[:1]
        self.z0 = float(np.median(first))
        self.rope = float(np.nanmedian(c["true_l"])) if "true_l" in c else 2.0
        c["alt"] = self.z0 - c["pos_z"]
        self.i_sp = None
        if "pos_sp_x" in c:
            on = np.flatnonzero(np.abs(c["pos_sp_x"]) + np.abs(c["pos_sp_y"]) + np.abs(c["pos_sp_z"]) > 0)
            self.i_sp = int(on[0]) if on.size else None
            for k in ("pos_sp_x", "pos_sp_y", "pos_sp_z"):                    # zero before arming = no set-point
                c[k] = np.where(np.arange(n) >= (self.i_sp if on.size else n), c[k], np.nan)
            c["alt_sp"] = self.z0 - c["pos_sp_z"]
            c["err_x"], c["err_y"], c["err_alt"] = c["pos_x"] - c["pos_sp_x"], c["pos_y"] - c["pos_sp_y"], c["alt"] - c["alt_sp"]
            c["err_xy"] = np.hypot(c["err_x"], c["err_y"])
        if "vel_x" in c:
            c["speed_xy"] = np.hypot(c["vel_x"], c["vel_y"])
        for a in ("roll", "pitch"):
            if f"sp_{a}" in c:
                c[f"err_{a}"] = c[f"sp_{a}"] - c[f"att_{a}"]
        up = np.flatnonzero(c["alt"] > self.rope + AIR_CLEAR_M)
        self.air = (int(up[0]), int(up[-1])) if up.size else None
        if "tcn_comp_cfg" in self.par or "tau_c_x" in c:
            cfg = self.par.get("tcn_comp_cfg")
            sign = cfg[9:11] if isinstance(cfg, list) and len(cfg) >= 11 else (-1, 1)
            on = "tau_c_x" in c and np.any(c.get("tcn_gain", zero) > 0.01)
            for k, s in zip("xy", sign):
                if f"tcn_tau_{k}" in c:
                    c[f"tcn_comp_{k}"] = c[f"tau_c_{k}"] if on else s * c[f"tcn_tau_{k}"]
        if "att_yaw" in c:                                                     # continuous angles: no jumps at +-180 deg in the chart
            c["att_yaw"] = np.unwrap(c["att_yaw"])
            if "sp_yaw" in c:
                c["sp_yaw"] = np.unwrap(c["sp_yaw"])
                c["sp_yaw"] += 2 * np.pi * np.round(np.nanmedian(c["att_yaw"] - c["sp_yaw"]) / (2 * np.pi))
        if "att_roll" in c:
            c["tilt_deg"] = DEG * np.arccos(np.clip(np.cos(c["att_roll"]) * np.cos(c["att_pitch"]), -1, 1))
        if "pay_alpha" not in c or "att_roll" not in c:
            return
        r, p, a, b = c["att_roll"], c["att_pitch"], c["pay_alpha"], c["pay_beta"]
        ex, ey, ez = np.sin(b), -np.sin(a) * np.cos(b), np.cos(a) * np.cos(b)  # rope direction in the body frame from the joint sensor
        self.rod_true = (ex, ey, ez)
        c["swing_deg"] = DEG * np.arccos(np.clip(-np.sin(p) * ex + np.cos(p) * np.sin(r) * ey + np.cos(p) * np.cos(r) * ez, -1, 1))
        if "tcn_alpha" not in c:
            return
        al, be = c["tcn_alpha"], c["tcn_beta"]
        ca, sa, cb, sb = np.cos(al), np.sin(al), np.cos(be), np.sin(be)
        ux, uy, uz = ca * sb, -sa, ca * cb                                     # rope direction in the yaw-free frame from the TCN
        bx, by, bz = self.rod_tcn = body_from_vertical(r, p, ux, uy, uz)
        c["est_alpha"], c["est_beta"] = np.arctan2(-by, bz), np.arcsin(np.clip(bx, -1, 1))
        c["est_err_alpha"], c["est_err_beta"] = c["est_alpha"] - a, c["est_beta"] - b
        c["est_swing_deg"] = DEG * np.arccos(np.clip(uz, -1, 1))
        if all(k in c for k in ("tcn_dalpha", "rate_p", "rate_q", "rate_r")):
            da, db, P, Q, W = c["tcn_dalpha"], c["tcn_dbeta"], c["rate_p"], c["rate_q"], c["rate_r"]
            ct = np.where(np.abs(np.cos(p)) > 0.05, np.cos(p), 0.05)
            dpsi = (Q * np.sin(r) + W * np.cos(r)) / ct
            vx, vy, vz = body_from_vertical(r, p, -sa * sb * da + ca * cb * db - dpsi * uy, -ca * da + dpsi * ux, -sa * cb * da - ca * sb * db)
            dx, dy, dz = vx - (Q * bz - W * by), vy - (W * bx - P * bz), vz - (P * by - Q * bx)
            c["est_dalpha"] = (by * dz - bz * dy) / np.maximum(by**2 + bz**2, 1e-6)
            c["est_dbeta"] = dx / np.maximum(np.sqrt(np.maximum(1 - bx**2, 0)), 1e-3)

    def compare(self, true, est, i0=0, i1=None):
        """(rmse, mean error, R2) of an estimate over the airborne part of a window, in the unit of the chart; None without data."""
        if self.air is None or true not in self.col or est not in self.col:
            return None
        s = slice(max(i0, self.air[0]), min(self.n if i1 is None else i1, self.air[1] + 1))
        k = META[true][0]
        r, e = self.col[true][s] * k, (self.col[est][s] - self.col[true][s]) * k
        ok = np.isfinite(r) & np.isfinite(e)
        if ok.sum() < 10:
            return None
        r, e = r[ok], e[ok]
        sst = float(np.sum((r - r.mean())**2))
        return rms(e), float(e.mean()), 1 - float(np.sum(e**2)) / sst if sst > 1e-12 else float("nan")

    def share(self):
        """Part of the total torque that the TCN supplied, roll and pitch, None when the torque is too small."""
        c, out = self.col, []
        for k in "xy":
            if self.air is None or f"tau_c_{k}" not in c or f"tau_total_{k}" not in c:
                out.append(None)
                continue
            s = slice(self.air[0], self.air[1] + 1)
            T, C = c[f"tau_total_{k}"][s], c[f"tau_c_{k}"][s]
            out.append(float(C @ T / (T @ T)) if rms(T) > SHARE_MIN_NM else None)
        return out

    def _summary(self):
        """[(label, value text, group)] for the overview."""
        c, p, out = self.col, self.par, []
        f = lambda x, d=2, u="": "không có" if x is None or not np.isfinite(x) else f"{x:.{d}f}{u}"
        cfg = lambda *ks: next((scalar(p, k) for k in ks if np.isfinite(scalar(p, k))), float("nan"))
        out += [("Thời lượng log", f(self.t[-1], 0, " s"), "Chuyến bay"), ("Dây / tải", f"{f(cfg('l'), 2)} m / {f(cfg('sdf_mp'), 2)} kg", "Chuyến bay"),
                ("Lệch điểm treo x / y", f"{f(cfg('sdf_lx'), 2)} / {f(cfg('sdf_ly'), 2)} m", "Chuyến bay"),
                ("Bù TCN", ("bật" if comp_on(p) else "tắt") + (f", mã node {int(cfg('tcn_model_select'))}" if np.isfinite(cfg("tcn_model_select")) else ""), "Chuyến bay")]
        self.lost = False
        if self.air is None:
            return out + [("Kết quả", "tải chưa rời đất", "Chuyến bay")]
        a = slice(self.air[0], self.air[1] + 1)
        if "tilt_deg" in c:
            self.lost = bool(np.nanmax(c["tilt_deg"][a]) > TILT_LOST_DEG)
            out.append(("Kết quả", "LẬT hoặc mất ổn định" if self.lost else "không lật", "Chuyến bay"))
        out.append(("Độ cao lớn nhất", f(np.nanmax(c["alt"]), 1, " m"), "Chuyến bay"))
        if "speed_xy" in c:
            step = np.hypot(np.diff(c["pos_x"][a]), np.diff(c["pos_y"][a]))
            out += [("Tốc độ ngang lớn nhất", f(np.nanmax(c["speed_xy"][a]), 1, " m/s"), "Chuyến bay"), ("Quãng đường ngang", f(np.nansum(step), 0, " m"), "Chuyến bay")]
        i1 = self.air[0]
        if self.i_sp is not None:
            i1 = int(np.searchsorted(self.t, self.t[self.i_sp] + SETTLE_S))
        late = slice(min(max(i1, self.air[0]), self.air[1]), self.air[1] + 1)
        if "err_xy" in c and self.i_sp is not None:
            g = "Bám vị trí (sau cất cánh)"
            out += [("Sai số ngang RMS / lớn nhất", f"{f(rms(c['err_xy'][late]))} / {f(np.nanmax(c['err_xy'][late]))} m", g), ("Sai số độ cao RMS", f(rms(c["err_alt"][late]), 2, " m"), g)]
        if "err_roll" in c:
            g, e = "Tư thế và tải", DEG * np.hypot(c["err_roll"], c["err_pitch"])
            to = slice(self.i_sp or 0, late.start + 1)
            out += [("Sai số góc lúc cất cánh, đỉnh", f(np.nanmax(e[to]), 1, "°"), g), ("Sai số góc sau cất cánh, RMS", f(rms(e[late]), 2, "°"), g),
                    ("Nghiêng thân lớn nhất", f(np.nanmax(c["tilt_deg"][late]), 1, "°"), g)]
        if "swing_deg" in c:
            out.append(("Góc lắc RMS / lớn nhất", f"{f(rms(c['swing_deg'][late]), 1)} / {f(np.nanmax(c['swing_deg'][late]), 1)}°", "Tư thế và tải"))
        g = "Mạng TCN"
        for name, tr, es in (("alpha", "pay_alpha", "est_alpha"), ("beta", "pay_beta", "est_beta")):
            m = self.compare(tr, es)
            if m:
                out.append((f"Sai số góc lắc {name}, RMSE", f(m[0], 2, "°"), g))
        if comp_on(p):
            sh = self.share()
            out.append(("Phần moment do TCN, roll / pitch", " / ".join("moment nhỏ" if x is None else f"{100 * x:.0f}%" for x in sh), g))
        return out
