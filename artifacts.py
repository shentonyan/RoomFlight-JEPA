"""Keep tracked benchmarks separate from new experiment runs."""
from pathlib import Path

REFERENCE = Path(__file__).resolve().parent / "matched"


def run_folder(path):
    dest = Path(path).resolve()
    if dest == REFERENCE or REFERENCE in dest.parents:
        raise ValueError("matched/ is the reference dataset. Use runs/ or another experiment directory.")
    return dest


def require_checkpoints(paths):
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Train the requested models first. Missing " + ", ".join(missing))
