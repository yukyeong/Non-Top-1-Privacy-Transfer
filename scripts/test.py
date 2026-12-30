"""Run the checkout's unittest suite with optional training tests."""
import os
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"),str(ROOT)]
for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","HF_HUB_OFFLINE"):
    os.environ.setdefault(var, "1")
if __name__ == "__main__":
    suite=unittest.defaultTestLoader.discover(str(ROOT/"tests"))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
