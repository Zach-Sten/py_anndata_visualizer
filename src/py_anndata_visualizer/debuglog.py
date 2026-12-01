"""
Lightweight file logging for diagnosing kernel stalls/crashes on large datasets.

Writes ``pyav_debug.log`` (and ``pyav_fault.log`` for hard crashes) into the current working
directory, or into $PYAV_LOG_DIR. Disable with PYAV_LOG=0.

What you get:
  * START/END line per callback (button id, payload size, duration, result type/size, RSS memory)
  * full tracebacks for any callback exception (these are otherwise swallowed unless debug=True)
  * a heartbeat every 5s with process + system memory — if the kernel dies, the last heartbeat
    shows the memory trend, and gaps in heartbeats show when the kernel was blocked
  * faulthandler output (segfault / fatal signal) in pyav_fault.log
"""
import faulthandler
import os
import threading
import time
import traceback
from contextlib import contextmanager

_enabled = os.environ.get("PYAV_LOG", "1") != "0"
_lock = threading.Lock()
_fh = None
_started = False
_current = {"name": None, "t0": None}


def _path(name):
    return os.path.join(os.environ.get("PYAV_LOG_DIR", os.getcwd()), name)


def _mem():
    try:
        import psutil
        rss = psutil.Process().memory_info().rss / 1e9
        vm = psutil.virtual_memory()
        return f"rss={rss:.2f}GB sys_avail={vm.available / 1e9:.1f}GB ({vm.percent:.0f}% used)"
    except Exception:
        try:
            import resource
            return f"maxrss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f}GB"
        except Exception:
            return "mem=?"


def log(msg):
    if not _enabled:
        return
    with _lock:
        try:
            _fh.write(f"{time.strftime('%H:%M:%S')} {msg}\n")
            _fh.flush()
        except Exception:
            pass


def _heartbeat():
    while True:
        time.sleep(5)
        cur = _current["name"]
        busy = f" busy_in={cur} for {time.time() - _current['t0']:.0f}s" if cur else " idle"
        log(f"HEARTBEAT {_mem()}{busy}")


def start():
    """Idempotent. Called when an interface is created."""
    global _fh, _started
    if not _enabled or _started:
        return
    _started = True
    try:
        _fh = open(_path("pyav_debug.log"), "a", buffering=1)
        faulthandler.enable(file=open(_path("pyav_fault.log"), "a"), all_threads=True)
        threading.Thread(target=_heartbeat, daemon=True, name="pyav-heartbeat").start()
        log(f"=== session start pid={os.getpid()} {_mem()} ===")
        print(f"[pyav] logging to {_path('pyav_debug.log')}")
    except Exception as e:
        print(f"[pyav] could not start logging: {e}")


@contextmanager
def track(name, payload_bytes=0):
    """Wrap a callback: logs start/end/duration/memory and any exception traceback."""
    t0 = time.time()
    _current["name"], _current["t0"] = name, t0
    log(f"START {name} payload={payload_bytes:,}B {_mem()}")
    try:
        yield
    except Exception:
        log(f"ERROR {name} after {time.time() - t0:.1f}s\n{traceback.format_exc()}")
        raise
    finally:
        _current["name"] = None
        log(f"END   {name} {time.time() - t0:.1f}s {_mem()}")
