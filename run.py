"""Non-Top-1-Privacy-Transfer command-line entry point for a source checkout."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from non_top_1_privacy_transfer.cli import main

if __name__ == "__main__":
    main()
