from __future__ import annotations

import shutil
import zipfile
from pathlib import Path


def extract_zipball(zip_bytes: bytes, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_dir.parent / "__tmp_repo.zip"
    tmp_zip.write_bytes(zip_bytes)
    with zipfile.ZipFile(tmp_zip, "r") as z:
        z.extractall(out_dir)
    tmp_zip.unlink(missing_ok=True)


def flatten_snapshot_root(snapshot_dir: Path) -> None:
    roots = [p for p in snapshot_dir.iterdir() if p.is_dir()]
    if len(roots) != 1:
        return

    root = roots[0]
    for child in root.iterdir():
        target = snapshot_dir / child.name
        if target.exists():
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
        shutil.move(str(child), str(target))
    root.rmdir()
