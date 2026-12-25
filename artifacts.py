"""Keep tracked benchmarks separate from new experiment runs."""
from pathlib import Path

REFERENCE = Path(__file__).resolve().parent / "matched"


def run_folder(path):
    dest = Path(path).resolve()
    for ref in (REFERENCE, REFERENCE.parent / 'studies', REFERENCE.parent / 'docs',
                REFERENCE.parent / 'demos', REFERENCE.parent / 'trials', REFERENCE.parent / 'research'):
        if dest == ref or ref in dest.parents:
            raise ValueError(f"{ref.name}/ contains published material. Use runs/ for new outputs.")
    return dest


def require_checkpoints(paths):
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Train the requested models first. Missing " + ", ".join(missing))
