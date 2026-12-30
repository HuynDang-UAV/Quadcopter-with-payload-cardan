"""gcs_journal.py  -  what the app writes itself during a session (folder Logs): the event text and the stick recording."""
import time
from pathlib import Path

# ============================== PARAMETERS ==============================
EVENT_PREFIX, STICK_PREFIX = "nhat_ky_", "can_lai_"
STICK_COLUMNS = ("wall_t", "sim_t", "stick_right", "stick_up", "want_n", "want_e", "sent_fwd", "sent_right", "sp_vn", "sp_ve", "vn", "ve", "swing_model_n", "swing_model_e")
ERROR_MARK = "LỖI  "
# ========================================================================


class Journal:
    """Every line goes to one text file per session and to the listeners (functions of one text)."""

    def __init__(self, folder):
        self.folder, stamp = Path(folder), time.strftime("%Y%m%d_%H%M%S")
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / f"{EVENT_PREFIX}{stamp}.txt"
        self.stick_path = self.folder / f"{STICK_PREFIX}{stamp}.csv"
        self.stick, self.listeners = None, []

    def write(self, text, error=False):
        line = time.strftime("%H:%M:%S  ") + (ERROR_MARK if error else "") + " ".join(text.split())
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass                                                 # a full disk must not stop a flight
        for fn in self.listeners:
            fn(line)

    def sticks(self, row):
        """One row while the drone is flown with the sticks (used to measure the delay between the stick and the drone)."""
        try:
            if self.stick is None:
                self.stick = open(self.stick_path, "w", encoding="utf-8", buffering=8192)
                self.stick.write(",".join(STICK_COLUMNS) + "\n")
            self.stick.write(",".join(f"{x:.4f}" for x in row) + "\n")
        except OSError:
            pass

    def close(self):
        if self.stick is not None:
            self.stick.close()
            self.stick = None

    def sessions(self):
        """Event files, newest first."""
        return sorted(self.folder.glob(EVENT_PREFIX + "*.txt"), reverse=True)
