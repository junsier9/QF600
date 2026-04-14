from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    from qf600.paths import get_paths, relative_to_root
    from qf600.pipeline import run_signal_pipeline

    paths = get_paths()
    signals_panel, numeric_signals = run_signal_pipeline(paths)
    print(f"Saved signals panel to {relative_to_root(paths.signals_panel)}")
    print(f"Base signals: {len(numeric_signals)}")
    print(f"Rows: {len(signals_panel):,}")


if __name__ == "__main__":
    main()
