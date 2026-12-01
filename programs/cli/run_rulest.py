#!/usr/bin/env python3
"""Entry point: `python3 programs/cli/run_rulest.py <base_wordlist> <target_wordlist> [options]`"""
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rulest.cli import main

if __name__ == '__main__':
    try:
        mp.set_start_method('spawn', force=True)
    except Exception:
        pass
    main()
