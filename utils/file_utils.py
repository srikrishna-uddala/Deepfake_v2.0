from pathlib import Path
from typing import List


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def find_subfolders(root_dir: Path) -> List[Path]:
    return [p for p in root_dir.iterdir() if p.is_dir()]


def list_images(root_dir: Path, extensions=None):
    if extensions is None:
        extensions = {".jpg", ".jpeg", ".png"}
    for path in root_dir.rglob("*"):
        if path.suffix.lower() in extensions:
            yield path
