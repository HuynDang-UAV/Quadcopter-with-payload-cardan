"""
gcs_gazebo.py  -  starts and stops PX4 SITL + Gazebo in WSL and watches whether they are running.

The start command is the one typed by hand before (make px4_sitl gz_x500_payload); HEADLESS=1 leaves out the 3-D window of Gazebo. The watcher also sees a
PX4 + Gazebo that was opened in a terminal. It only looks into WSL while WSL is running, so the app never wakes WSL by itself. All work is done by threads.
"""
import queue
import subprocess
import threading
import time

# ============================== PARAMETERS ==============================
DISTRO = "Ubuntu-22.04"
PX4_DIR = "$HOME/PX4-Autopilot"
MAKE_COMMAND = "make px4_sitl gz_x500_payload"
RUN_SH, STOP_SH, WATCH_SH = "/tmp/gcs_gz_run.sh", "/tmp/gcs_gz_stop.sh", "/tmp/gcs_gz_watch.sh"      # written by the app at every use
LOG_FILE, PGID_FILE = "/tmp/gcs_gz.log", "/tmp/gcs_gz.pgid"
STDIN_FIFO = "/tmp/gcs_gz.in"                # silent input of the PX4 console: with a closed input PX4 prints its prompt without end (15 MB/s, one CPU core)
READY_TOKEN = "Ready for takeoff!"           # printed by PX4 when it accepts an ARM
START_TIMEOUT_S = 240.0                      # PX4 may be compiled first
STOP_TIMEOUT_S, WRITE_TIMEOUT_S, LIST_TIMEOUT_S = 40.0, 40.0, 15.0
WATCH_S = 1.0                                # period of the watcher inside WSL
SLEEP_S = 2.0                                # period of the question "is WSL running" while it is not
POLL_S = 0.2
STALE_S = 5.0                                # no line of the watcher for this long = unknown, shown as not running
LOG_TAIL, ERROR_CHARS = 6, 400               # end of the PX4 text shown after a failed start
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# ========================================================================

RUN_TEXT = f"""#!/usr/bin/env bash
export DISPLAY="${{DISPLAY:-:0}}" WAYLAND_DISPLAY="${{WAYLAND_DISPLAY:-wayland-0}}" XDG_RUNTIME_DIR="${{XDG_RUNTIME_DIR:-/mnt/wslg/runtime-dir}}"
export QT_X11_NO_MITSHM=1 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA GALLIUM_DRIVER=d3d12
if [ "$1" = gui ]; then unset HEADLESS; else export HEADLESS=1; fi
ps -o pgid= -p $$ | tr -d ' ' > {PGID_FILE}
rm -f {STDIN_FIFO}; mkfifo {STDIN_FIFO}
cd "{PX4_DIR}" && exec {MAKE_COMMAND} <> {STDIN_FIFO}
"""
STOP_TEXT = f"""#!/usr/bin/env bash
PAT='[g]cs_gz_run[.]sh|[m]ake px4_[s]itl|[b]in/px4([[:space:]]|$)|[g]z sim|[g]z-sim|[r]uby.*gz sim'
SELF=$(ps -o pgid= -p $$ | tr -d ' ')
PG=$(tr -dc 0-9 < {PGID_FILE} 2>/dev/null)
group() {{ if [ -n "$PG" ] && [ "$PG" -gt 1 ] && [ "$PG" != "$SELF" ] && pgrep -g "$PG" -f "$PAT" > /dev/null; then kill "-$1" -- "-$PG" 2>/dev/null; fi; }}
gone() {{ for _ in $(seq 1 20); do pgrep -f "$PAT" > /dev/null || return 0; sleep 0.2; done; return 1; }}
group TERM; pkill -TERM -f "$PAT"
if ! gone; then group KILL; pkill -KILL -f "$PAT"; gone; fi
rm -f {PGID_FILE} {STDIN_FIFO}
if pgrep -af "$PAT" | cut -c1-120 | grep .; then echo STOP_INCOMPLETE; exit 1; fi
rm -f /tmp/px4_lock-* /tmp/px4-sock-*
echo STOP_OK
"""
# one line per period: server, window, PX4 running, PX4 ready (text of the PX4 started by the app)
WATCH_TEXT = f"""#!/usr/bin/env bash
while true; do
    P=$(ps -eo args)
    has() {{ grep -Eq "$1" <<< "$P" && echo 1 || echo 0; }}
    R=$(grep -aFq "{READY_TOKEN}" {LOG_FILE} 2>/dev/null && echo 1 || echo 0)
    echo "GZ $(has 'gz sim (server|.*-s( |$))') $(has 'gz sim (gui|.*-g( |$))') $(has 'bin/px4( |$)') $R" || exit 0
    sleep {WATCH_S}
done
"""

OFF, STARTING, RUNNING, STOPPING = "off", "starting", "running", "stopping"


def wsl(*args):
    return ["wsl.exe", "-d", DISTRO, "--", *args]


def run_bash(command, timeout, text=None):
    """(exit code, output) of a short command in WSL."""
    try:
        r = subprocess.run(wsl("bash", "-c", command), input=(text or "").encode(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout, creationflags=NO_WINDOW)
    except subprocess.TimeoutExpired:
        return 124, f"WSL không trả lời trong {timeout:.0f} giây"
    except OSError as exc:
        return 127, str(exc)
    return r.returncode, r.stdout.decode("utf-8", errors="replace").strip()


def write_script(path, text):
    code, out = run_bash(f"cat > {path}", WRITE_TIMEOUT_S, text)
    if code:
        raise RuntimeError(f"không ghi được {path} trong WSL: {out}")


class GazeboRunner:
    def __init__(self):
        self.messages = queue.Queue()                    # texts for the app
        self.job = None                                  # STARTING or STOPPING while the app does it
        self.server = self.window = self.px4 = self.log_ready = False
        self.seen_at = -1e9
        self.host = None                                 # wsl.exe that carries the PX4 + Gazebo started by the app
        self.own = self.own_ready = False                # started by this app; PX4 has reported that it is ready
        self.want_stop = threading.Event()
        self.closed = threading.Event()
        self.watch_host = None
        self.ending = False
        self.worker = None

    # ---------------------------------------------------------------- called by the app (never blocks)
    def open(self):
        threading.Thread(target=self._watch, daemon=True, name="GazeboWatch").start()

    @property
    def state(self):
        if self.job:
            return self.job
        return RUNNING if self.any() else OFF

    def any(self):
        return time.monotonic() - self.seen_at < STALE_S and (self.server or self.px4 or self.window)

    def status(self):
        """(text, level) for the status icon; level: 0 off, 1 not usable yet, 2 good."""
        if self.job == STARTING:
            return "đang khởi động", 1
        if self.job == STOPPING:
            return "đang tắt", 1
        if not self.any():
            return "chưa chạy", 0
        if not self.server:
            return ("PX4 đang chạy, chưa thấy Gazebo" if self.px4 else "chỉ còn cửa sổ 3D, bấm Tắt Gazebo"), 1
        if not self.px4:
            return "đang chạy nhưng PX4 thì không, cần tắt rồi mở lại", 1
        if self.own and not self.own_ready:
            return "đang chạy, chờ PX4 sẵn sàng", 1
        return "đang chạy, " + ("có cửa sổ 3D" if self.window else "không có cửa sổ 3D"), 2

    def start(self, gui):
        if self.job or self.any():
            return
        self.want_stop.clear()
        self.job = STARTING
        self._work(self._start, gui)

    def stop(self):
        """Stops every PX4 SITL + Gazebo in WSL, also one that was opened in a terminal."""
        if self.job == STARTING:
            self.want_stop.set()                         # the starting thread stops it
        elif self.job is None:
            self.job = STOPPING
            self._work(self._stop)

    def close(self):
        """End of the app: a PX4 + Gazebo started here is stopped (without a window nobody would notice it), another one stays. Sets self.closed when done."""
        self.ending = True
        threading.Thread(target=self._close, daemon=True).start()

    # ---------------------------------------------------------------- worker threads
    def _work(self, target, *args):
        self.worker = threading.Thread(target=self._guard, args=(target, *args), daemon=True, name="GazeboWork")
        self.worker.start()

    def _guard(self, target, *args):
        try:
            target(*args)
        except Exception as exc:
            self.messages.put(f"LỖI Gazebo: {' '.join(str(exc).split())[:ERROR_CHARS]}")
        self.job = None

    def _stop_all(self):
        self.own = self.own_ready = False
        write_script(STOP_SH, STOP_TEXT)
        code, out = run_bash(f"bash {STOP_SH}", STOP_TIMEOUT_S)
        if self.host is not None:
            if self.host.poll() is None:
                self.host.terminate()
            self.host = None
        if code:
            raise RuntimeError("chưa tắt hết: " + out)
        self.server = self.window = self.px4 = self.log_ready = False

    def _stop(self):
        self._stop_all()
        self.messages.put("Đã tắt PX4 + Gazebo.")

    def _start(self, gui):
        self._stop_all()                                 # a rest of an earlier run would be used by PX4 instead of a new world
        write_script(RUN_SH, RUN_TEXT)
        run_bash(f"rm -f {LOG_FILE}", WRITE_TIMEOUT_S)
        if self.want_stop.is_set():
            return
        self.host = subprocess.Popen(wsl("bash", "-lc", f"bash {RUN_SH} {'gui' if gui else 'headless'} > {LOG_FILE} 2>&1"), stdin=subprocess.DEVNULL,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
        t0 = time.monotonic()
        while not (self.server and self.px4):
            time.sleep(POLL_S)
            late = time.monotonic() - t0 > START_TIMEOUT_S
            if self.want_stop.is_set():
                self._stop_all()
                return self.messages.put("Đã hủy khởi động Gazebo.")
            if self.host.poll() is not None or late:
                _, tail = run_bash(f"tail -n {LOG_TAIL} {LOG_FILE}", WRITE_TIMEOUT_S)
                self._stop_all()
                raise RuntimeError(("quá lâu mà chưa chạy. " if late else "không khởi động được. ") + tail)
        self.own = True

    def _close(self):
        if self.job == STARTING:
            self.want_stop.set()
        if self.worker is not None:
            self.worker.join(STOP_TIMEOUT_S)
        if self.own:
            try:
                self._stop_all()
            except Exception:
                pass
        if self.watch_host is not None and self.watch_host.poll() is None:
            self.watch_host.terminate()
        self.closed.set()

    # ---------------------------------------------------------------- watcher
    @staticmethod
    def _wsl_running():
        try:
            out = subprocess.run(["wsl.exe", "--list", "--running", "--quiet"], capture_output=True, timeout=LIST_TIMEOUT_S, creationflags=NO_WINDOW).stdout
        except (OSError, subprocess.TimeoutExpired):
            return False
        return DISTRO in out.decode("utf-16-le", errors="ignore").replace("\0", "").split()

    def _watch(self):
        while not self.ending:
            try:
                if self._wsl_running():
                    write_script(WATCH_SH, WATCH_TEXT)
                    self.watch_host = subprocess.Popen(wsl("bash", WATCH_SH), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
                    for line in self.watch_host.stdout:
                        self._line(line.decode("ascii", errors="ignore").split())
            except (OSError, RuntimeError):
                pass
            time.sleep(SLEEP_S)

    def _line(self, x):
        if len(x) != 5 or x[0] != "GZ":
            return
        self.server, self.window, self.px4, self.log_ready = (v == "1" for v in x[1:])
        self.seen_at = time.monotonic()
        if self.own and self.job is None:
            if not (self.server and self.px4):
                self.own = self.own_ready = False
                self.messages.put("LỖI Gazebo: PX4 hoặc Gazebo đã tự tắt.")
            elif self.log_ready and not self.own_ready:
                self.own_ready = True
                self.messages.put("PX4 + Gazebo đã sẵn sàng.")
