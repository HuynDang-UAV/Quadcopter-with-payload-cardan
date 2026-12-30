"""gcs_config.py  -  the one configuration file of the app (config.json next to app_main.py): groups, start values, allowed ranges, explanations."""
import json
import math
import os
from pathlib import Path

# ============================== PARAMETERS ==============================
APP_DIR = Path(__file__).resolve().parents[1]                   # folder of app_main.py
PROJECT_DIR = APP_DIR.parent
CONFIG_FILE = APP_DIR / "config.json"                           # written by the app, also read by InitParamGcs.m
LOG_DIR = APP_DIR / "Logs"                                      # event log, stick log, MATLAB text, exported pictures
APPLIED_FILE = LOG_DIR / "gcs_applied.json"                     # written by InitParamGcs.m: values in use
FLIGHT_LOG_DIR = PROJECT_DIR / "matlab_simulink_log"            # flight logs of collect_log.m
OLD_SETTINGS = APP_DIR / "gcs_settings.json"                    # file of the older app, read once when config.json does not exist
NO_LIMIT = 1000.0                                               # upper end of an input that has no real limit
# group -> key -> (start value, smallest, largest, text)
FIELDS = {
    "che_do": {"demo": (0, 0, 1, "1: chạy thử app một mình, không cần PX4 và Simulink. 0: bay thật")},
    "tai_treo": {"L": (2.0, 0.5, 4.0, "chiều dài dây [m]"), "mp": (0.8, 0.01, 1.0, "khối lượng tải [kg]"),
                 "lx": (0.10, -0.15, 0.15, "lệch điểm treo theo trục x [m]"), "ly": (0.10, -0.15, 0.15, "lệch điểm treo theo trục y [m]")},
    "dong_hoc": {"v_xy": (4.0, 0.2, NO_LIMIT, "tốc độ ngang tối đa của lộ trình và quỹ đạo [m/s], tốc độ thật tùy hình dạng đường bay"),
                 "a_xy": (3.0, 0.2, NO_LIMIT, "gia tốc ngang tối đa của lộ trình và quỹ đạo [m/s^2]"),
                 "v_z": (1.8, 0.2, NO_LIMIT, "tốc độ lên xuống tối đa [m/s]"), "a_z": (1.2, 0.2, NO_LIMIT, "gia tốc lên xuống tối đa [m/s^2]"),
                 "yaw_rate": (45.0, 5.0, 171.0, "tốc độ xoay mũi [độ/s]"), "h_takeoff": (8.0, 2.0, 40.0, "độ cao cất cánh [m]")},
    "can_lai": {"stick_v": (5.0, 0.2, NO_LIMIT, "tốc độ ngang khi đẩy hết cần [m/s]"), "stick_acc": (3.0, 0.2, NO_LIMIT, "gia tốc và lực hãm của cần [m/s^2]"),
                "stick_swing": (0.3, 0.0, 2.0, "mức giảm lắc của cần. 0: nhạy nhất nhưng tải lắc mạnh, lớn hơn: êm hơn nhưng trôi xa hơn"),
                "jerk": (10.0, 1.0, NO_LIMIT, "độ gắt khi đổi gia tốc [m/s^3]"), "key_stick": (0.7, 0.1, 1.0, "độ lệch của cần khi lái bằng phím, 1 là hết cần")},
    "lo_trinh": {"bay_muot": (1, 0, 1, "1: bay mượt theo đường cong, 0: bay bám theo các đoạn thẳng nối điểm"),
                 "quay_mui": (0, 0, 1, "1: mũi drone hướng theo đường bay (lộ trình và quỹ đạo), 0: mũi giữ nguyên hướng")},
    "giao_dien": {"joystick": (1, 0, 1, "1: hiện hai cần ảo"), "light": (0, 0, 1, "1: nền sáng, 0: nền tối"),
                  "cua_so_gz": (1, 0, 1, "1: mở cửa sổ 3D của Gazebo khi khởi động từ app, 0: Gazebo chạy ngầm")},
}
TRAJ_GROUP = "quy_dao"                                          # code -> [A, B, height change H, laps] shown when the trajectory is selected
TRAJ_DEFAULTS = {1: (30.0, 16.0, 0.0, 2), 2: (37.6, 15.0, 8.0, 2), 3: (15.0, 15.0, 0.0, 2), 4: (12.0, 12.0, 10.0, 3)}
TRAJ_TEXT = "mã quỹ đạo: [biên độ trước sau A, biên độ trái phải B, chênh lệch độ cao H, số vòng]. 1 số 8 phẳng, 2 đồng hồ cát, 3 vòng tròn hoặc elip, 4 xoắn ốc"
HELP_NOTE = "Đóng app trước khi sửa file này. App tự ghi lại file mỗi khi bạn đổi số trên màn hình."
# ========================================================================


def read_json(path):
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


class Config:
    """values[key] = number of any group; traj[code] = (A, B, H, laps). note = text for the user when the file was not usable."""

    def __init__(self, path=CONFIG_FILE):
        self.path, self.note = Path(path), ""
        raw = read_json(self.path)
        if not raw and self.path.exists():
            bad = self.path.with_name("config_loi.json")
            os.replace(self.path, bad)
            self.note = f"config.json bị lỗi cú pháp, app dùng số mặc định. File cũ được giữ lại với tên {bad.name}."
        old = read_json(OLD_SETTINGS) if not raw and self.path == CONFIG_FILE else {}
        old.pop("jerk", None)                                    # belonged to the older stick law
        self.values = {}
        for group, keys in FIELDS.items():
            given = raw.get(group) if isinstance(raw.get(group), dict) else old
            for key, (start, lo, hi, _) in keys.items():
                x = given.get(key)
                self.values[key] = min(max(float(x), lo), hi) if _number(x) else float(start)
        self.traj = {}
        given = raw.get(TRAJ_GROUP) if isinstance(raw.get(TRAJ_GROUP), dict) else {}
        for code, start in TRAJ_DEFAULTS.items():
            x = given.get(str(code))
            self.traj[code] = tuple(x) if isinstance(x, list) and len(x) == 4 and all(map(_number, x)) else start
        if not self.path.exists():
            self.save()

    def range(self, key):
        return next(keys[key][1:3] for keys in FIELDS.values() if key in keys)

    def set(self, key, value):
        self.values[key] = float(round(value, 4))

    def save(self):
        """Writes a new file and then replaces the old one, so MATLAB never reads half a file."""
        num = lambda x: int(x) if float(x).is_integer() else x
        out = {"luu_y": HELP_NOTE}
        for group, keys in FIELDS.items():
            out[group] = {k: num(self.values[k]) for k in keys}
        out[TRAJ_GROUP] = {str(c): [num(x) for x in v] for c, v in self.traj.items()}
        out["giai_thich"] = {k: v[3] for keys in FIELDS.values() for k, v in keys.items()}
        out["giai_thich"][TRAJ_GROUP] = TRAJ_TEXT
        tmp = self.path.with_suffix(".tmp")
        text = json.dumps(out, indent=2, ensure_ascii=False)
        for c, v in out[TRAJ_GROUP].items():                      # one trajectory per line
            text = text.replace(f'"{c}": ' + json.dumps(v, indent=2).replace("\n", "\n    "), f'"{c}": {json.dumps(v)}')
        tmp.write_text(text + "\n", encoding="utf-8")
        os.replace(tmp, self.path)
