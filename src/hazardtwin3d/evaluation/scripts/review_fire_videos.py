#!/usr/bin/env python3
"""Compatibility entry point: review only fire videos by default."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hazardtwin3d.evaluation.scripts.review_videos import main

if __name__ == '__main__':
    raise SystemExit(main(default_categories=('fire',)))
