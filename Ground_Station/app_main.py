"""
app_main.py  -  ground station of the thesis project. Run this file with the VS Code Run button (environment huyndang_3.9).

    config.json   all settings. "demo": 1 = try the app alone, "demo": 0 = real flight with Simulink
    Library/      code of the app
    Logs/         event text of every session, recording of the sticks, MATLAB text, exported pictures
Flight logs (CSV + JSON) are written by Simulink into matlab_simulink_log/ as before; the page "Nhật ký" of the app opens them.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "Library"))

import gcs_window                       # noqa: E402  (needs the path set above)
from gcs_config import Config           # noqa: E402

if __name__ == "__main__":
    sys.exit(gcs_window.run(Config()))
