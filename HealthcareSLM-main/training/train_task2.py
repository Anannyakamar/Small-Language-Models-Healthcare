"""Training script placeholder for Task 2: Simplifying Discharge Instructions & Bengali Translation.

Planned configuration:
- Base model: Qwen2.5-1.5B-Instruct
- Method: 4-bit QLoRA (subject to hardware compatibility)
- Output adapter: ``models/task2_adapter/``
"""

from pathlib import Path
import os


def get_output_dir() -> Path:
    """Return the configurable Task 2 adapter output directory."""
    root = Path(os.environ.get("HEALTHCARESLM_ROOT", Path(__file__).resolve().parent.parent))
    return root / "models" / "task2_adapter"


def train() -> None:
    """Run Task 2 QLoRA fine-tuning (not yet implemented in Phase 1)."""
    raise NotImplementedError("Task 2 training will be implemented in a later phase.")


if __name__ == "__main__":
    train()
