#!/usr/bin/env python3
"""RULEOPS entry point for the shared-memory, spawn-safe Rulestripper."""
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rulest.rulestripper import main


if __name__ == "__main__":
    mp.freeze_support()
    main()
