"""Entry: python src/infer_instance_seg.py  (from repo root)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from instance_seg.infer import main

if __name__ == "__main__":
    main()
