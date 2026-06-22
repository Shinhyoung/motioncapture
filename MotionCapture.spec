# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for MotionCapture (D455 + YOLO Pose → BVH/FBX).

Build (PowerShell):
    pyinstaller --noconfirm MotionCapture.spec
Output:
    dist/MotionCapture/MotionCapture.exe   (onedir bundle, distribute the whole folder)
"""
from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

block_cipher = None

datas = []
binaries = []
hiddenimports = []

# Bundle the YOLO weights and Blender script next to the exe so paths are stable.
datas += [
    ("yolov8n-pose.pt", "."),
    ("assets/bvh_to_fbx.py", "assets"),
]

# Ultralytics ships data files (configs, fonts) and dynamically-imported modules.
datas += collect_data_files("ultralytics")
hiddenimports += collect_submodules("ultralytics")

# setuptools._vendor.jaraco.text reads 'Lorem ipsum.txt' on import — bundle it.
datas += collect_data_files("setuptools")

# pyrealsense2 native dlls
binaries += collect_dynamic_libs("pyrealsense2")
hiddenimports += collect_submodules("pyrealsense2")

# scipy: ensure submodules used by Rotation are available
hiddenimports += [
    "scipy.spatial.transform",
    "scipy.spatial.transform._rotation",
    "scipy.special._cdflib",
]

# Some lazy ultralytics deps
hiddenimports += ["torchvision", "torchvision.ops", "psutil", "yaml"]

a = Analysis(
    ["main.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "matplotlib",
        "pandas",
        "PyQt5",
        "PyQt6",
        "PySide2",
        "PySide6",
        "notebook",
        "IPython",
    ],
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
    name="MotionCapture",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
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
    name="MotionCapture",
)
