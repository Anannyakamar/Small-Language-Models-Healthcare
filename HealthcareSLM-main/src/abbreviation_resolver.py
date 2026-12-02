"""Task 1 inference module: Clinical Abbreviation Resolution.

Phase 1 placeholder: will load the base model and Task 1 LoRA adapter locally
to disambiguate clinical abbreviations using sentence context.
"""

from pathlib import Path
import os


def get_adapter_dir() -> Path:
    """Return the configurable Task 1 LoRA adapter directory path."""
    root = Path(os.environ.get("HEALTHCARESLM_ROOT", Path(__file__).resolve().parent.parent))
    return root / "models" / "task1_adapter"


def resolve_abbreviation(text: str) -> str:
    """Resolve ambiguous clinical abbreviations in a medical sentence.

    Args:
        text: Input clinical sentence containing one or more abbreviations.

    Returns:
        Sentence or structured output with context-resolved expansions.
    """
    raise NotImplementedError("Task 1 abbreviation resolution is not implemented yet (Phase 1).")
