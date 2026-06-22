"""Convert BVH → FBX by invoking Blender CLI."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional


def find_blender_executable() -> Optional[str]:
    """Locate the blender executable.

    Order: BLENDER_EXE env var → PATH → common Windows install dirs.
    """
    env = os.environ.get("BLENDER_EXE")
    if env and Path(env).exists():
        return env

    on_path = shutil.which("blender")
    if on_path:
        return on_path

    candidates = []
    pf = os.environ.get("ProgramFiles", r"C:\Program Files")
    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    for root in (pf, pf86):
        blender_root = Path(root) / "Blender Foundation"
        if blender_root.exists():
            for ver_dir in sorted(blender_root.iterdir(), reverse=True):
                exe = ver_dir / "blender.exe"
                if exe.exists():
                    candidates.append(str(exe))

    return candidates[0] if candidates else None


def bvh_to_fbx(
    bvh_path: str,
    fbx_path: str,
    blender_script: str,
    blender_exe: Optional[str] = None,
    timeout_sec: int = 120,
) -> bool:
    """Call Blender CLI to convert BVH → FBX. Returns True on success."""
    exe = blender_exe or find_blender_executable()
    if not exe:
        print(
            "[fbx_convert] Blender not found. Set BLENDER_EXE env var or install Blender. "
            "BVH is still saved; you can convert manually."
        )
        return False

    cmd = [
        exe,
        "--background",
        "--python", blender_script,
        "--",
        str(Path(bvh_path).resolve()),
        str(Path(fbx_path).resolve()),
    ]
    print(f"[fbx_convert] Running: {' '.join(cmd)}")
    try:
        res = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout_sec
        )
    except subprocess.TimeoutExpired:
        print("[fbx_convert] Blender timed out.")
        return False

    if res.returncode != 0:
        print("[fbx_convert] Blender failed:")
        print(res.stdout)
        print(res.stderr)
        return False

    print(res.stdout.splitlines()[-5:] if res.stdout else "")
    return Path(fbx_path).exists()
