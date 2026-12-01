"""Headless Chromium CDP client, secure loopback static server, and process utilities."""

from __future__ import annotations

import atexit
import functools
import http.server
import json
import os
import shutil
import socketserver
import subprocess
import tempfile
import threading
import time
import urllib.parse
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def find_chromium_binary() -> str | None:
    """Locate local headless Chromium / Chrome / Edge binary (no remote downloads)."""
    env_p = os.environ.get("STUDIO_CHROME_BIN") or os.environ.get("CHROME_PATH")
    if env_p and Path(env_p).exists():
        return env_p
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
        shutil.which("chrome"),
        shutil.which("msedge"),
    ]
    for c in candidates:
        if c and Path(c).exists():
            return str(c)
    return None


def _current_process_rss_mb() -> float:
    """Return current process peak/working set RSS in MB (Windows ctypes or POSIX fallback)."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            hproc = k32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(hproc, ctypes.byref(counters), counters.cb):
                return round(counters.PeakWorkingSetSize / (1024 * 1024), 2)
    except Exception:
        pass
    return 0.0


def validate_safe_relpath(root_dir: Path, raw_url_path: str) -> Path | None:
    """Path-traversal-safe resolver for local loopback static server."""
    clean = raw_url_path.split("?", 1)[0].split("#", 1)[0]
    try:
        decoded = urllib.parse.unquote(clean)
    except Exception:
        return None
    if "\x00" in decoded or "\\" in decoded:
        return None
    parts = [p for p in decoded.split("/") if p]
    if not parts:
        parts = ["index.html"]
    for part in parts:
        if part in (".", "..") or part.startswith("."):
            return None
    root_resolved = root_dir.resolve()
    candidate = (root_resolved.joinpath(*parts)).resolve()
    if not candidate.is_relative_to(root_resolved):
        return None
    return candidate


class _LoopbackHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args: Any, root_dir: Path, **kwargs: Any) -> None:
        self._root_dir = root_dir
        super().__init__(*args, directory=str(root_dir), **kwargs)

    def do_GET(self) -> None:
        safe = validate_safe_relpath(self._root_dir, self.path)
        if safe is None:
            self.send_error(403, "Forbidden path traversal")
            return
        if not safe.exists() or not safe.is_file():
            self.send_error(404, "Not found")
            return
        ctype = "text/html; charset=utf-8" if safe.suffix == ".html" else "application/json; charset=utf-8"
        if safe.suffix == ".svg":
            ctype = "image/svg+xml"
        elif safe.suffix == ".css":
            ctype = "text/css; charset=utf-8"
        elif safe.suffix == ".ttf":
            ctype = "font/ttf"
        elif safe.suffix == ".otf":
            ctype = "font/otf"
        data = safe.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:
        return


def _start_loopback_server(root_dir: Path) -> tuple[socketserver.TCPServer, int]:
    handler = functools.partial(_LoopbackHandler, root_dir=root_dir)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = int(server.server_address[1])
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, port


def close_process(proc: subprocess.Popen, *, timeout: float = 5.0) -> None:
    """Reap the process (and Windows child tree) and close owned streams, even on startup failure."""
    try:
        if os.name == "nt" and proc.pid and proc.poll() is None:
            # Terminate the full Windows process tree while helpers (crashpad/GPU/renderer)
            # are still attached to the parent PID so profile locks are released cleanly.
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                    )
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=timeout)
        else:
            proc.wait()
        if os.name == "nt" and proc.pid:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
    finally:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None and not stream.closed:
                try:
                    stream.close()
                except OSError:
                    pass


def _launch_chrome_cdp(url: str, width: int, height: int, user_data_dir: Path) -> tuple[subprocess.Popen[str], str]:
    """Try GPU compositing on Windows; retry startup once in a fresh CPU profile."""
    mode = os.environ.get("STUDIO_CHROME_GPU", "auto").lower()
    if mode not in ("auto", "gpu", "cpu"):
        raise ValueError("STUDIO_CHROME_GPU must be auto, gpu or cpu")
    gpu = mode == "gpu" or (mode == "auto" and os.name == "nt")
    try:
        return _launch_chrome_once(url,width,height,user_data_dir,gpu=gpu)
    except (RuntimeError, OSError, TimeoutError):
        if not gpu:
            raise
        fallback = user_data_dir / "cpu_fallback"
        fallback.mkdir(parents=True, exist_ok=False)
        print("      ! Chromium GPU startup failed; retrying with software compositing")
        return _launch_chrome_once(url,width,height,fallback,gpu=False)


def _launch_chrome_once(url: str, width: int, height: int, user_data_dir: Path, *, gpu: bool) -> tuple[subprocess.Popen[str], str]:
    chrome = find_chromium_binary()
    if not chrome:
        raise RuntimeError("No local Chrome/Chromium/Edge binary found on system for HyperFramesBackend.")
    cmd = [
        chrome,
        "--headless=new",
        *([] if gpu else ["--disable-gpu"]),
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-networking",
        "--disable-extensions",
        "--disable-crash-reporter",
        "--noerrdialogs",
        "--mute-audio",
        f"--user-data-dir={user_data_dir}",
        "--remote-debugging-port=0",
        f"--window-size={width},{height}",
        "about:blank",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True)
    ws_url = ""
    deadline = time.monotonic() + 15.0
    port_file = user_data_dir / "DevToolsActivePort"
    while time.monotonic() < deadline:
        if port_file.exists():
            try:
                lines = [ln.strip() for ln in port_file.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
            except OSError:
                lines = []
            if len(lines) >= 2:
                ws_url = f"ws://127.0.0.1:{lines[0]}{lines[1]}"
                break
        if proc.poll() is not None:
            code = proc.returncode
            close_process(proc)
            raise RuntimeError(f"Chromium exited early ({code}).")
        time.sleep(0.05)

    if not ws_url:
        close_process(proc)
        raise RuntimeError("Timed out waiting for Chromium DevToolsActivePort.")

    import urllib.request

    port = ws_url.split("://127.0.0.1:", 1)[1].split("/", 1)[0]
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=5) as response:
            pages = json.loads(response.read().decode("utf-8"))
        page_ws = next((p["webSocketDebuggerUrl"] for p in pages if p.get("type") == "page" and "webSocketDebuggerUrl" in p), "")
        if not page_ws:
            raise RuntimeError("No page WebSocket debugger URL exposed by Chromium.")
    except BaseException:
        close_process(proc)
        raise
    return proc, page_ws


def _is_local_resource(url: str) -> bool:
    """Allow local renderer assets without accepting lookalike host prefixes."""
    try:
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme in ("data", "blob", "about"):
            return True
        return (parsed.scheme == "http"
                and parsed.hostname in ("127.0.0.1", "localhost")
                and parsed.username is None and parsed.password is None
                and parsed.port is not None)
    except ValueError:
        return False


class _CDPClient:
    """Minimal synchronous CDP WebSocket client using `websockets`."""

    def __init__(self, ws_url: str) -> None:
        from websockets.sync.client import connect

        self._ws = connect(ws_url, max_size=32 * 1024 * 1024)
        self._msg_id = 0

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._msg_id += 1
        cid = self._msg_id
        self._ws.send(json.dumps({"id": cid, "method": method, "params": params or {}}))
        deadline = time.monotonic() + 30.0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"CDP {method} timed out.")
            raw = self._ws.recv(timeout=remaining)
            msg = json.loads(raw)
            if msg.get("method") == "Fetch.requestPaused":
                rid = msg["params"]["requestId"]
                req_url = str(msg["params"].get("request", {}).get("url", ""))
                allow = _is_local_resource(req_url)
                self._msg_id += 1
                if allow:
                    self._ws.send(json.dumps({"id": self._msg_id, "method": "Fetch.continueRequest", "params": {"requestId": rid}}))
                else:
                    self._ws.send(json.dumps({"id": self._msg_id, "method": "Fetch.failRequest", "params": {"requestId": rid, "errorReason": "BlockedByClient"}}))
                continue
            if msg.get("id") == cid:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} failed: {msg['error']}")
                result = msg.get("result", {})
                if "exceptionDetails" in result:
                    details = result["exceptionDetails"]
                    raise RuntimeError(f"CDP JavaScript exception: {details.get('exception', {}).get('description') or details.get('text')}")
                return result

    def close(self) -> None:
        self._ws.close()


# Warm browser reuse is opt-in until Windows GPU/CPU parity is measured.
# One process, one active lease, fresh incognito context per video.
_WARM_LOCK = threading.RLock()
_WARM: dict[str, Any] = {}
_WARM_MAX_JOBS = 8


def _close_warm_locked() -> None:
    proc = _WARM.get("proc")
    profile = _WARM.get("profile")
    _WARM.clear()
    try:
        if proc is not None:
            close_process(proc)
    finally:
        if profile is not None:
            shutil.rmtree(profile, ignore_errors=True)


def close_warm_browser() -> None:
    with _WARM_LOCK:
        _close_warm_locked()


atexit.register(close_warm_browser)


def _warm_target(width: int, height: int) -> tuple[_CDPClient, str, str]:
    import urllib.request
    proc = _WARM.get("proc")
    if proc is None or proc.poll() is not None or _WARM.get("jobs", 0) >= _WARM_MAX_JOBS:
        _close_warm_locked()
        profile = Path(tempfile.mkdtemp(prefix="hf_warm_"))
        _WARM["profile"] = profile
        proc, page = _launch_chrome_cdp("about:blank", width, height, profile)
        _WARM["proc"] = proc
        _WARM["base"] = "http://" + urllib.parse.urlsplit(page).netloc
        _WARM["jobs"] = 0
    base = _WARM["base"]
    with urllib.request.urlopen(base + "/json/version", timeout=5) as response:
        browser_url = json.load(response)["webSocketDebuggerUrl"]
    browser = _CDPClient(browser_url)
    try:
        context = browser.call("Target.createBrowserContext")["browserContextId"]
        target = browser.call("Target.createTarget", {"url":"about:blank","browserContextId":context})["targetId"]
        with urllib.request.urlopen(base + "/json/list", timeout=5) as response:
            pages = json.load(response)
        ws = next(p["webSocketDebuggerUrl"] for p in pages if p.get("id") == target)
        _WARM["jobs"] += 1
        return browser, context, ws
    except BaseException:
        browser.close()
        raise


@contextmanager
def browser_lease(url: str, width: int, height: int, profile: Path, *, force_cold: bool = False):
    """Yield a page socket, disposing all per-job state; never reuse a failed process."""
    if not force_cold and os.environ.get("STUDIO_CHROME_WARM", "0") == "1":
        with _WARM_LOCK:
            try:
                browser, context, ws = _warm_target(width, height)
            except Exception:
                _close_warm_locked()
                print("      ! Warm Chromium unavailable; using isolated cold browser")
            else:
                try:
                    yield ws
                    browser.call("Target.disposeBrowserContext", {"browserContextId": context})
                except BaseException:
                    _close_warm_locked()
                    raise
                finally:
                    browser.close()
                return
    proc, ws = _launch_chrome_cdp(url, width, height, profile)
    try:
        yield ws
    finally:
        close_process(proc)
