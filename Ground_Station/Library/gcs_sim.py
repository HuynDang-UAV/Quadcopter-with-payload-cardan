"""
gcs_sim.py  -  runs the Simulink flight model without a MATLAB window (MATLAB Engine for Python, environment huyndang_3.9).

SimRunner has its own thread, so the app never waits for MATLAB. The model runs exactly as with its Run button: InitFcn (InitParamGcs, WSL processes) and
StopFcn (collect_log, stop of the WSL processes) belong to the model. MATLAB stays open between flights, so only the first start is slow.
"""
import os
import queue
import subprocess
import threading
import time
from pathlib import Path

from gcs_config import FLIGHT_LOG_DIR, LOG_DIR, PROJECT_DIR

# ============================== PARAMETERS ==============================
MODEL = "Quad_Pay_SMC_Adaptive_TCN_GCS"
DIARY_FILE = LOG_DIR / "gcs_matlab.log"        # text of InitFcn / StopFcn, warnings and errors of the model (Diagnostic Viewer)
LOG_TIMER_NAME = "collect_log_retry"                               # timer of collect_log.m that waits for the logged data
POLL_S = 0.5
ENGINE_START_TIMEOUT_S, CALL_TIMEOUT_S, START_TIMEOUT_S = 180.0, 120.0, 240.0
STOP_TIMEOUT_S, LOG_TIMEOUT_S, CLOSE_TIMEOUT_S = 60.0, 40.0, 90.0
QUIT_WAIT_S = 15.0                                                 # MATLAB gets this long to leave by itself, then its process is ended
ERROR_CHARS = 600
# ========================================================================

OFF, BOOT, STARTING, RUNNING, STOPPING = "off", "boot", "starting", "running", "stopping"
STATE_TEXT = {OFF: "Simulink: chưa chạy", BOOT: "Đang mở MATLAB ngầm (lần đầu khoảng 1 phút)...", STARTING: "Đang khởi tạo model và các tiến trình WSL...",
              RUNNING: "Simulink đang chạy ngầm", STOPPING: "Đang dừng Simulink và lưu log..."}


class SimRunner:
    def __init__(self):
        self.state, self.eng = OFF, None
        self.messages = queue.Queue()               # texts for the log box of the app
        self.jobs = queue.Queue()
        self.want_stop = threading.Event()
        self.closed = threading.Event()
        self.slx_mtime = None
        self.pid = None                             # process of the MATLAB opened here (never the one of a MATLAB window)
        self.thread = None

    # ---------------------------------------------------------------- called by the app (never blocks)
    def start(self):
        if self.state != OFF:
            return
        self.want_stop.clear()
        self.state = BOOT if self.eng is None else STARTING
        if self.thread is None:
            self.thread = threading.Thread(target=self._loop, daemon=True, name="SimRunner")
            self.thread.start()
        self.jobs.put("fly")

    def stop(self):
        self.want_stop.set()

    def close(self):
        """Ask for an orderly end (stop the model, save the log, quit MATLAB); self.closed is set when it is finished."""
        self.want_stop.set()
        if self.thread is None:
            self.closed.set()
        else:
            self.jobs.put("quit")

    # ---------------------------------------------------------------- worker thread
    def _loop(self):
        while True:
            job = self.jobs.get()
            if job == "quit":
                self._quit()
                self.closed.set()
                return
            try:
                self._fly()
            except Exception as exc:
                self.messages.put("LỖI MATLAB: " + self._short(exc) + f" (chi tiết: {DIARY_FILE.name} trong Ground_Station/Logs)")
                self._recover()
            self.state = OFF

    @staticmethod
    def _short(exc):
        return " ".join(str(exc).split())[:ERROR_CHARS] or type(exc).__name__

    def _wait(self, fut, timeout, what):
        t0 = time.monotonic()
        while not fut.done():
            if time.monotonic() - t0 > timeout:
                fut.cancel()
                raise RuntimeError(f"{what} quá {timeout:.0f} giây")
            time.sleep(0.05)
        return fut.result()

    def _call(self, expr, nargout=0, timeout=CALL_TIMEOUT_S):
        return self._wait(self.eng.eval(expr, nargout=nargout, background=True), timeout, "Lệnh MATLAB")

    def _status(self):
        return str(self._call(f"get_param('{MODEL}','SimulationStatus')", 1)).strip().lower()

    def _boot(self):
        import matlab.engine                         # slow import, only when needed
        self.eng = self._wait(matlab.engine.start_matlab("-nodesktop -nosplash", background=True), ENGINE_START_TIMEOUT_S, "Mở MATLAB")
        self.pid = int(self._call("feature('getpid')", 1))
        DIARY_FILE.parent.mkdir(exist_ok=True)
        q = lambda p: str(p).replace("'", "''")
        self._call(f"cd('{q(PROJECT_DIR)}'); addpath('{q(PROJECT_DIR)}'); fid = fopen('{q(DIARY_FILE)}','w'); if fid > 0, fclose(fid); end; sldiagviewer.diary('{q(DIARY_FILE)}');")   # plain diary() misses the text of the model callbacks
        self.messages.put("Đã mở MATLAB ngầm.")

    def _load(self):
        slx = PROJECT_DIR / (MODEL + ".slx")
        mtime = os.path.getmtime(slx)
        if mtime != self.slx_mtime:                  # first flight, or the model was saved again in the MATLAB window
            self._call(f"rehash; if bdIsLoaded('{MODEL}'), close_system('{MODEL}', 0); end; load_system('{MODEL}');")
            self.slx_mtime = mtime
        self._call(f"set_param(0,'CurrentSystem','{MODEL}');")

    def _fly(self):
        if self.eng is None:
            self.state = BOOT
            self._boot()
        if self.want_stop.is_set():
            return
        self.state = STARTING
        self._load()
        before = self._logs()
        self._wait(self.eng.set_param(MODEL, "SimulationCommand", "start", background=True, nargout=0), START_TIMEOUT_S, "Khởi động model")
        t0, seen = time.monotonic(), False
        while True:
            st = self._status()
            if st in ("running", "paused"):
                if not seen:
                    seen, self.state = True, RUNNING
                    self.messages.put("Simulink đã chạy ngầm.")
            elif st == "stopped" and (seen or time.monotonic() - t0 > 3 * POLL_S):
                break
            elif not seen and time.monotonic() - t0 > START_TIMEOUT_S:
                raise RuntimeError("Model không chạy được")
            if self.want_stop.is_set() and st in ("running", "paused"):
                self.state = STOPPING
                self._call(f"set_param('{MODEL}','SimulationCommand','stop');", timeout=STOP_TIMEOUT_S)
                self.want_stop.clear()
            time.sleep(POLL_S)
        self.state = STOPPING
        t0 = time.monotonic()
        while time.monotonic() - t0 < LOG_TIMEOUT_S and int(self._call(f"numel(timerfindall('Name','{LOG_TIMER_NAME}'))", 1)) > 0:
            time.sleep(POLL_S)
        new = sorted(self._logs() - before)
        if new:
            self.messages.put("Simulink đã dừng. Đã lưu log " + ", ".join(Path(p).name for p in new) + ".")
        else:
            self.messages.put(f"Simulink đã dừng nhưng KHÔNG có log mới. Xem Ground_Station/Logs/{DIARY_FILE.name}.")

    @staticmethod
    def _logs():
        return {str(p) for p in FLIGHT_LOG_DIR.glob("*/*.csv")}

    def _recover(self):
        """After an error: stop the model and the WSL processes; if MATLAB does not answer any more, forget it (the next start opens a new one)."""
        if self.eng is None:
            return
        try:
            self._call(f"try, if bdIsLoaded('{MODEL}'), set_param('{MODEL}','SimulationCommand','stop'); end, catch, end; try, tcn_run_callback('stop'); catch, end;",
                       timeout=STOP_TIMEOUT_S)
        except Exception:
            self.eng, self.slx_mtime = None, None
            self._end_process(0.0)

    def _alive(self):
        r = subprocess.run(["tasklist", "/FI", f"PID eq {self.pid}", "/FI", "IMAGENAME eq MATLAB.exe", "/NH"], capture_output=True, text=True,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        return str(self.pid) in r.stdout

    def _end_process(self, wait_s):
        """MATLAB sometimes stays open after quit(); it would keep several GB of memory."""
        t0 = time.monotonic()
        while self.pid is not None and self._alive():
            if time.monotonic() - t0 >= wait_s:
                subprocess.run(["taskkill", "/PID", str(self.pid), "/F"], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
                break
            time.sleep(POLL_S)
        self.pid = None

    def _quit(self):
        self.state = STOPPING
        if self.eng is not None:
            try:
                self._call("sldiagviewer.diary('off'); bdclose('all');", timeout=STOP_TIMEOUT_S)
                self.eng.quit()
            except Exception:
                pass
            self.eng = None
        self._end_process(QUIT_WAIT_S)
        self.state = OFF
