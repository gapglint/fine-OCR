"""Desktop launcher: runs the local server on 127.0.0.1 and shows the UI in a native window (no browser)."""

from __future__ import annotations

import os
import shutil
import socket
import sys
import threading
import time


def _prepare_workdir() -> None:
    # data/font_cache and data/*.npz are cwd-relative; point them at a writable per-user folder.
    base = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "fine_ocr")
    os.makedirs(os.path.join(base, "data"), exist_ok=True)
    os.chdir(base)
    # windowed exe has no console: sys.stdout/stderr are None and logging would crash on write.
    if sys.stdout is None or sys.stderr is None:
        log = open(os.path.join(base, "fine_ocr.log"), "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stdout or log
        sys.stderr = sys.stderr or log


OPENED_DIR = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "fine_ocr", "opened")


def _remove_old_opened(max_age_s: float = 86400) -> None:
    """Files from 'Excel로 열기' are user data: drop them a day later (Excel may still hold today's open)."""
    if not os.path.isdir(OPENED_DIR):
        return
    for n in os.listdir(OPENED_DIR):
        f = os.path.join(OPENED_DIR, n)
        try:
            if time.time() - os.path.getmtime(f) > max_age_s:
                os.remove(f)
        except OSError:
            pass  # still open in Excel: try again next start


SMALL_SIZE, WIDE_SIZE = (440, 400), (1180, 720)


def _tint_title_bar(window) -> None:
    """Windows 11: paint the native title bar in the header's dark teal so bar and header read as one strip.
    Snap, resize and the system buttons stay native. Older Windows ignores the attributes."""
    import ctypes

    try:
        hwnd = window.native.Handle.ToInt64()
        dwm = ctypes.windll.dwmapi
        # COLORREF is 0x00BBGGRR: caption #10302c, caption text #e8f3f1 (border left default: dark edges look heavy)
        for attr, colorref in ((35, 0x002C3010), (36, 0x00F1F3E8)):
            dwm.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(ctypes.c_int(colorref)), 4)
    except Exception:
        pass  # cosmetic only


def _create_window(*args, **kwargs):
    import webview

    w = webview.create_window(*args, **kwargs)
    w.events.shown += lambda: _tint_title_bar(w)
    return w


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _Api:
    """Exposed to the page as window.pywebview.api: native Save As for exports."""

    def __init__(self, base_url: str):
        self._base = base_url
        self._window = None

    def open_font_folder(self) -> str:
        """Fonts a document uses but this PC lacks go here; they are loaded privately, never installed."""
        from .font_backend import USER_FONT_DIR

        os.makedirs(USER_FONT_DIR, exist_ok=True)
        os.startfile(USER_FONT_DIR)
        return USER_FONT_DIR

    def set_wide(self, wide: bool) -> None:
        """자세히: widen the small window to the right for the table preview, 접기: back to the small size."""
        if self._window is not None:
            self._window.resize(*(WIDE_SIZE if wide else SMALL_SIZE))

    def open_editor(self, job_id: str) -> None:
        """전체 편집: the full editor in its own large window, on the job the small window started."""
        import webview

        if not job_id.isalnum():
            return
        _create_window("fine_ocr - 전체 편집", f"{self._base}/editor?job={job_id}", js_api=self,
                              width=1400, height=900, min_size=(900, 600))

    def open_export(self, path: str, filename: str) -> str:
        """Excel로 열기: write to the per-user 'opened' folder and open with the default app (no Save As)."""
        if not path.startswith("/api/jobs/"):
            return ""
        stem, ext = os.path.splitext(os.path.basename(filename))
        dest = os.path.join(OPENED_DIR, f"{stem}_{time.strftime('%H%M%S')}{ext}")  # a name Excel has not locked
        os.makedirs(OPENED_DIR, exist_ok=True)
        self._fetch(path, dest)
        os.startfile(dest)
        return dest

    def _fetch(self, path: str, dest: str) -> None:
        import urllib.request

        # bypass system/corporate proxy: it would not route 127.0.0.1
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(self._base + path) as r, open(dest, "wb") as f:
            f.write(r.read())

    def save_export(self, path: str, filename: str) -> str:
        import webview

        if not path.startswith("/api/jobs/"):  # only our own export routes
            return ""
        save_kind = getattr(getattr(webview, "FileDialog", None), "SAVE", None) or webview.SAVE_DIALOG
        dest = self._window.create_file_dialog(save_kind, save_filename=os.path.basename(filename))
        if not dest:
            return ""
        dest = dest if isinstance(dest, str) else dest[0]
        self._fetch(path, dest)
        return dest


def main() -> None:
    _prepare_workdir()
    import uvicorn
    import webview

    from .web import app, remove_stale_temp_dirs

    remove_stale_temp_dirs()  # left by a run that was killed or crashed
    _remove_old_opened()

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_config=None, access_log=False))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)

    base_url = f"http://127.0.0.1:{port}"
    api = _Api(base_url)
    api._window = _create_window(
        "fine_ocr", base_url + "/", js_api=api, width=SMALL_SIZE[0], height=SMALL_SIZE[1], min_size=(360, 340)
    )
    # the installed exe carries assets/icon.ico itself; a source run would show python.exe's icon
    dev_icon = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "icon.ico")
    webview.start(icon=dev_icon if not getattr(sys, "frozen", False) and os.path.isfile(dev_icon) else None)
    server.should_exit = True
    # uploaded files and exports are private user data: don't leave copies in %TEMP%
    from .web import JOBS

    for job in list(JOBS.values()):
        job.cancel_event.set()
        shutil.rmtree(job.temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
