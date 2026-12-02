"""Preprocessing and train/validation/test splitting utilities.

Phase 1 placeholder: will format cleaned datasets for Task 1 (MeDAL and Indian
clinical abbreviations) and Task 2 (discharge instruction simplification and
Bengali translation).
"""

from pathlib import Path
import os


def get_splits_dir() -> Path:
    """Return the configurable data splits directory path."""
    root = Path(os.environ.get("HEALTHCARESLM_ROOT", Path(__file__).resolve().parent.parent))
    return root / "data" / "splits"


def prepare_splits(processed_dir: Path, splits_dir: Path) -> None:
    """Create reproducible train, validation, and test splits.

    Args:
        processed_dir: Directory containing cleaned Task 1 or Task 2 data.
        splits_dir: Destination directory for dataset splits.
    """
    raise NotImplementedError("Preprocessing and splitting will be implemented in Phase 2.")
