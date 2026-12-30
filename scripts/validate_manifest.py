"""Validate an H1 manifest without opening any outcomes."""
from pathlib import Path
import sys
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root),str(root/"src")]
from non_top_1_privacy_transfer.cli import main
if __name__=="__main__":
    sys.argv.insert(1,"validate")
    main()
