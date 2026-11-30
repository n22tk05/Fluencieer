# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Fluencieer Windows System Tray App (`Fluencieer.exe`).

Build command (run from `local-server/`):
    .venv\\Scripts\\pyinstaller.exe packaging/Fluencieer.spec --noconfirm
"""

from pathlib import Path

block_cipher = None
ROOT = Path(SPECPATH).parent

a = Analysis(
    [str(ROOT / "app" / "tray.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=[
        (str(ROOT / "assets"), "assets"),
    ],
    hiddenimports=[
        "pystray._win32",
        "PIL._tkinter_finder",
        "keyring.backends.Windows",
        "pyaudiowpatch",
        "websockets.asyncio.server",
        "websockets.asyncio.client",
        "httpx",
        "pydantic",
        "psutil",
        "numpy",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest", "mypy", "ruff", "matplotlib", "scipy"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Fluencieer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,  # Zero black terminal window — runs silently in Windows System Tray
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Fluencieer",
)
