"""Run the full pipeline end to end: Tasks 1-5, then assemble results.json and the ablation table.

    python code/run_all.py              # everything
    python code/run_all.py --from 3     # resume from Task 3 (earlier outputs must exist)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

from config import ROOT

STEPS = ["task1_bm25.py", "task2_dense.py", "task3_combine_rerank.py", "task4_domain_finetune.py",
         "task5_verification.py", "build_results.py"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", type=int, default=1, help="first task to run (1-5)")
    args = ap.parse_args()
    for script in STEPS[args.start - 1:]:
        t0 = time.perf_counter()
        print(f"\n{'=' * 70}\n>>> {script}\n{'=' * 70}", flush=True)
        subprocess.run([sys.executable, str(ROOT / "code" / script)], check=True, cwd=ROOT)
        print(f"<<< {script} finished in {time.perf_counter() - t0:.0f}s", flush=True)
    subprocess.run([sys.executable, str(ROOT / "check_format.py"), str(ROOT)], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
