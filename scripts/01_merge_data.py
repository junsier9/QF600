from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    from qf600.paths import get_paths, relative_to_root
    from qf600.pipeline import run_merge_pipeline

    paths = get_paths()
    merged = run_merge_pipeline(paths)
    print(f"Saved merged panel to {relative_to_root(paths.merged_final)}")
    print(f"Rows: {len(merged):,}")
    print(f"Columns: {len(merged.columns)}")


if __name__ == "__main__":
    main()
