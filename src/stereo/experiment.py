"""Record the actual inputs and working source used by one reconstruction."""

import hashlib
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from . import config
from .image_io import find_calibration_images


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def record_inputs(output: Path, references: dict[str, Path]) -> dict:
    """Snapshot the working source and identify inputs before matching.

    Parameters
    ----------
    output : Path
        Private experiment directory, published only after evaluation.
    references : dict
        Optional disparity (px) and depth (mm) reference paths.

    Returns
    -------
    dict
        Source revision, archive checksum, input checksums and runtime versions.
        A source-only installation has no Git commit.
    """
    root = config.ROOT
    commit = None
    if (root / ".git").exists():
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()

    # Archive the files on disk, including local changes and new modules.
    source = output / "source.zip"
    with ZipFile(source, "x", compression=ZIP_DEFLATED) as archive:
        for name in ("main.py", "pyproject.toml", "uv.lock"):
            archive.write(root / name, name)
        for path in sorted((root / "src" / "stereo").rglob("*.py")):
            archive.write(path, path.relative_to(root))

    images = [
        config.LEFT_IMAGE,
        config.RIGHT_IMAGE,
        *find_calibration_images(config.CALIB_DIR),
    ]
    return {
        "git_commit": commit,
        "source_sha256": _sha256(source),
        "image_sha256": {str(p.relative_to(root)): _sha256(p) for p in images},
        "reference_sha256": {name: _sha256(path) for name, path in references.items()},
        "python": platform.python_version(),
        "versions": {
            name: version(name)
            for name in (
                "numpy",
                "numba",
                "opencv-python",
                "pillow",
                "matplotlib",
                "open3d",
            )
        },
    }
