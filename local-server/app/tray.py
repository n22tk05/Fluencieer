"""Fluencieer Windows System Tray App & Complete Uninstall Cleanup (`app/tray.py`).

Runs `FluencieerLocalServer` silently in the background (no black console window) with a
Windows System Tray icon (`pystray`) providing:
- Live status indicator (`127.0.0.1:8765`)
- 1-click `GEMINI_API_KEY` dialog stored securely in Windows Credential Manager (`keyring`)
- Open `.txt` session transcripts folder (`session_logs/`)
- Toggle "Start with Windows" (`HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run`)
- Clean Exit (stops WS server, WASAPI loopback, and terminates `llama-server.exe`)

Also provides `--cleanup-all` (invoked automatically by `Fluencieer-Setup.iss` during Uninstall):
- Terminates running `Fluencieer.exe` / `llama-server.exe` processes
- Removes Windows startup registry entry
- Deletes stored `GEMINI_API_KEY` from Windows Credential Manager
- Deletes `%LOCALAPPDATA%\\Fluencieer` (downloaded models, binaries, caches, logs)
"""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import traceback
from typing import Any
import webbrowser

from PIL import Image, ImageDraw, ImageFont
import psutil
import pystray

from app.core.config import ServerConfig
from app.stt.gemini_stt import KEYRING_ACCOUNT, KEYRING_SERVICE, resolve_gemini_api_key
from app.main import FluencieerLocalServer
from app.core.session_recorder import DEFAULT_LOGS_DIR

APP_NAME = "Fluencieer"
RUN_REG_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"


def _create_tray_icon(color: str = "#2563eb") -> Image.Image:
    """Render a crisp 64x64 Fluencieer tray icon in memory (no external .ico dependency)."""
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse((4, 4, 60, 60), fill=color)
    try:
        font = ImageFont.truetype("segoeui.ttf", 36)
    except Exception:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), "F", font=font)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    draw.text(((64 - w) / 2, (64 - h) / 2 - 4), "F", fill="#ffffff", font=font)
    return img


def _get_autostart_command() -> str:
    if getattr(sys, "frozen", False):
        return f'"{sys.executable}"'
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    exe = pythonw if pythonw.is_file() else Path(sys.executable)
    return f'"{exe}" -m app.tray'


def is_autostart_enabled() -> bool:
    if sys.platform != "win32":
        return False
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_REG_PATH, 0, winreg.KEY_READ) as key:
            val, _ = winreg.QueryValueEx(key, APP_NAME)
            return bool(val)
    except OSError:
        return False


def set_autostart(enabled: bool) -> bool:
    if sys.platform != "win32":
        return False
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_REG_PATH, 0, winreg.KEY_SET_VALUE) as key:
            if enabled:
                winreg.SetValueEx(key, APP_NAME, 0, winreg.REG_SZ, _get_autostart_command())
            else:
                try:
                    winreg.DeleteValue(key, APP_NAME)
                except FileNotFoundError:
                    pass
        return True
    except OSError:
        return False


def run_complete_cleanup() -> int:
    """Remove ALL Fluencieer runtime data, credentials, autostart keys, and processes (Uninstall)."""
    my_pid = os.getpid()

    # 1. Stop any other running Fluencieer / llama-server processes
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            pid = int(proc.info["pid"])
            name = str(proc.info.get("name") or "").lower()
            if pid == my_pid:
                continue
            if name in {"fluencieer.exe", "llama-server.exe"}:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except psutil.TimeoutExpired:
                    proc.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied, Exception):
            pass

    # 2. Remove Windows Startup registry entry
    set_autostart(False)

    # 3. Delete GEMINI_API_KEY from Windows Credential Manager
    try:
        import keyring

        keyring.delete_password(KEYRING_SERVICE, KEYRING_ACCOUNT)
    except Exception:
        pass

    # 4. Delete %LOCALAPPDATA%\Fluencieer (models, llama-server, caches, logs)
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        app_data_dir = Path(local_app_data) / APP_NAME
        if app_data_dir.exists():
            shutil.rmtree(app_data_dir, ignore_errors=True)

    # 5. Also clean local session_logs inside install directory if present
    if DEFAULT_LOGS_DIR.exists():
        shutil.rmtree(DEFAULT_LOGS_DIR, ignore_errors=True)

    return 0


def _prompt_gemini_api_key() -> None:
    """Open a lightweight Tkinter dialog to save/clear GEMINI_API_KEY in Windows Credential Manager."""
    try:
        import keyring
        import tkinter as tk
        from tkinter import messagebox
    except Exception:
        return

    current = resolve_gemini_api_key() or ""
    root = tk.Tk()
    root.title("Fluencieer — GEMINI_API_KEY")
    root.geometry("420x155")
    root.resizable(False, False)
    root.attributes("-topmost", True)

    tk.Label(
        root,
        text="Nhập GEMINI_API_KEY (lưu mã hóa trong Windows Credential Manager):",
        anchor="w",
    ).pack(fill="x", padx=14, pady=(14, 6))

    var = tk.StringVar(value=current)
    entry = tk.Entry(root, textvariable=var, show="*", width=52)
    entry.pack(fill="x", padx=14, pady=(0, 12))
    entry.focus_set()

    btn_frame = tk.Frame(root)
    btn_frame.pack(fill="x", padx=14)

    def _save() -> None:
        val = var.get().strip()
        try:
            if val:
                keyring.set_password(KEYRING_SERVICE, KEYRING_ACCOUNT, val)
                os.environ["GEMINI_API_KEY"] = val
                messagebox.showinfo(APP_NAME, "Đã lưu GEMINI_API_KEY an toàn!", parent=root)
            else:
                try:
                    keyring.delete_password(KEYRING_SERVICE, KEYRING_ACCOUNT)
                except Exception:
                    pass
                os.environ.pop("GEMINI_API_KEY", None)
                messagebox.showinfo(APP_NAME, "Đã xóa GEMINI_API_KEY.", parent=root)
        except Exception as exc:
            messagebox.showerror(APP_NAME, f"Không lưu được key: {exc}", parent=root)
        root.destroy()

    tk.Button(btn_frame, text="Lưu", width=12, command=_save).pack(side="right", padx=(6, 0))
    tk.Button(btn_frame, text="Hủy", width=10, command=root.destroy).pack(side="right")
    root.bind("<Return>", lambda _ev: _save())
    root.mainloop()


class FluencieerTrayApp:
    """Hosts `FluencieerLocalServer` in a background asyncio thread behind a Windows Tray icon."""

    def __init__(self) -> None:
        self._config = ServerConfig.from_env()
        self._server: FluencieerLocalServer | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._status_text = "Đang khởi động Local Server..."
        self._icon: pystray.Icon | None = None

    def _run_server_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        server = FluencieerLocalServer(self._config)
        self._server = server

        async def _runner() -> None:
            try:
                # If llama-server.exe or Qwen GGUF is missing (fresh end-user install), download automatically
                if not self._config.llama_server_path.is_file() or not self._config.qwen_model_path.is_file():
                    self._status_text = "Đang tải model & llama-server (lần đầu)..."
                    if self._icon is not None:
                        self._icon.title = f"Fluencieer — {self._status_text}"
                        self._icon.update_menu()
                        try:
                            self._icon.notify(
                                "Lần đầu khởi chạy: đang tự động tải llama-server và model Qwen2.5 3B (~2.0 GB)...",
                                "Fluencieer",
                            )
                        except Exception:
                            pass
                    from app.llm.downloader import AssetDownloader

                    downloader = AssetDownloader(self._config, server.diagnostics)
                    for spec in downloader.missing_assets():
                        await downloader.ensure_asset(spec)

                await server.start(enable_sidecar=True)
                self._status_text = f"Đang chạy (127.0.0.1:{server.ws_server.bound_port})"
                if self._icon is not None:
                    self._icon.icon = _create_tray_icon("#16a34a")
                    self._icon.title = f"Fluencieer — {self._status_text}"
                    self._icon.update_menu()
                    try:
                        self._icon.notify(
                            f"Đã sẵn sàng trên 127.0.0.1:{server.ws_server.bound_port}. Bấm mũi tên (^) ở góc phải Taskbar để thấy icon F.",
                            "Fluencieer đang chạy",
                        )
                    except Exception:
                        pass
                await server._stop_event.wait()
            except FileNotFoundError as exc:
                self._write_tray_error(exc)
                self._status_text = f"Thiếu file: {exc}"
                if self._icon is not None:
                    self._icon.icon = _create_tray_icon("#dc2626")
                    self._icon.title = f"Fluencieer — {self._status_text}"
                    self._icon.update_menu()
                    try:
                        self._icon.notify(
                            f"Thiếu file: {exc}",
                            "Fluencieer — Lỗi khởi động",
                        )
                    except Exception:
                        pass
            except OSError as exc:
                self._write_tray_error(exc)
                self._status_text = "Lỗi: Cổng 8765 đang bận (hãy tắt terminal cũ)"
                if self._icon is not None:
                    self._icon.icon = _create_tray_icon("#dc2626")
                    self._icon.title = f"Fluencieer — {self._status_text}"
                    self._icon.update_menu()
                    try:
                        self._icon.notify(
                            f"Không mở được cổng 8765 ({exc}). Hãy tắt cửa sổ terminal local-server cũ rồi mở lại.",
                            "Fluencieer — Lỗi khởi động",
                        )
                    except Exception:
                        pass
            except Exception as exc:
                self._write_tray_error(exc)
                self._status_text = f"Lỗi khởi động: {type(exc).__name__}"
                if self._icon is not None:
                    self._icon.icon = _create_tray_icon("#dc2626")
                    self._icon.title = f"Fluencieer — {self._status_text}"
                    self._icon.update_menu()
                    try:
                        self._icon.notify(
                            f"{type(exc).__name__}: {exc}",
                            "Fluencieer — Lỗi khởi động",
                        )
                    except Exception:
                        pass
            finally:
                await server.stop()

        try:
            loop.run_until_complete(_runner())
        finally:
            loop.close()

    @staticmethod
    def _write_tray_error(exc: Exception) -> None:
        try:
            log_dir = Path(os.environ.get("LOCALAPPDATA", ".")) / APP_NAME
            log_dir.mkdir(parents=True, exist_ok=True)
            with (log_dir / "tray.log").open("a", encoding="utf-8") as fh:
                fh.write(f"\n--- TRAY ERROR: {type(exc).__name__}: {exc} ---\n")
                fh.write(traceback.format_exc())
        except Exception:
            pass

    def _open_inspector(self, _icon: pystray.Icon, _item: Any) -> None:
        url = (
            self._server.inspector_url
            if self._server is not None
            else self._config.inspector_base_url
        )
        try:
            webbrowser.open(url)
        except Exception:
            pass

    def _open_logs_folder(self, _icon: pystray.Icon, _item: Any) -> None:
        DEFAULT_LOGS_DIR.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(str(DEFAULT_LOGS_DIR))  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", str(DEFAULT_LOGS_DIR)])

    def _open_api_key_dialog(self, _icon: pystray.Icon, _item: Any) -> None:
        threading.Thread(target=_prompt_gemini_api_key, daemon=True).start()

    def _toggle_autostart(self, icon: pystray.Icon, _item: Any) -> None:
        set_autostart(not is_autostart_enabled())
        icon.update_menu()

    def _quit(self, icon: pystray.Icon, _item: Any) -> None:
        if self._server is not None and self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._server.request_stop)
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        icon.stop()

    def run(self) -> int:
        # In pythonw.exe / PyInstaller --noconsole, sys.stdout & sys.stderr are None!
        # Redirect to %LOCALAPPDATA%\Fluencieer\tray.log so print/log_event never crash silently.
        if sys.stdout is None or sys.stderr is None:
            log_dir = Path(os.environ.get("LOCALAPPDATA", ".")) / APP_NAME
            log_dir.mkdir(parents=True, exist_ok=True)
            log_fh = (log_dir / "tray.log").open("a", encoding="utf-8", buffering=1)
            if sys.stdout is None:
                sys.stdout = log_fh
            if sys.stderr is None:
                sys.stderr = log_fh

        self._thread = threading.Thread(target=self._run_server_thread, daemon=True, name="fluencieer-server")
        self._thread.start()

        menu = pystray.Menu(
            pystray.MenuItem(lambda _item: self._status_text, None, enabled=False),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Mở White-Box Inspector (Web)", self._open_inspector),
            pystray.MenuItem("Cài đặt GEMINI_API_KEY...", self._open_api_key_dialog),
            pystray.MenuItem("Mở thư mục bản ghi .txt", self._open_logs_folder),
            pystray.MenuItem(
                "Tự khởi động cùng Windows",
                self._toggle_autostart,
                checked=lambda _item: is_autostart_enabled(),
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Thoát Fluencieer", self._quit),
        )
        self._icon = pystray.Icon(
            APP_NAME,
            _create_tray_icon("#2563eb"),
            "Fluencieer — Đang khởi động...",
            menu,
        )
        self._icon.run()
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fluencieer Windows System Tray Launcher")
    parser.add_argument(
        "--cleanup-all",
        action="store_true",
        help="Uninstall helper: kill processes, remove startup key, wipe Credential Manager key & %LOCALAPPDATA%\\Fluencieer",
    )
    args = parser.parse_args(argv)
    if args.cleanup_all:
        return run_complete_cleanup()
    return FluencieerTrayApp().run()


if __name__ == "__main__":
    raise SystemExit(main())
