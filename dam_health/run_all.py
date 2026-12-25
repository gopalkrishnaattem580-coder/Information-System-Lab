"""run_all.py - run every step in order (about 3 minutes on 4 cores)."""
import subprocess
import sys
from pathlib import Path

for step in ("koyna_check", "dam_response", "forecast", "alarms", "remaining_life", "figures"):
    print(f"\n=== {step} ===", flush=True)
    subprocess.run([sys.executable, f"{step}.py"], cwd=Path(__file__).resolve().parent, check=True)
