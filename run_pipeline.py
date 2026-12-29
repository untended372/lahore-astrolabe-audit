"""One-command verification & build runner for lahore-astrolabe-audit (v0.4)."""
import subprocess
import sys

STEPS = [
    [sys.executable, "scripts/verify_ephemeris.py"],
    [sys.executable, "scripts/measure_pointers.py", "--self-test"],
    [sys.executable, "scripts/multi_epoch_audit.py", "--self-test"],
    [sys.executable, "scripts/astropy_audit.py", "--self-test"],
    [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
]

for cmd in STEPS:
    print(f"\n>>> Running: {' '.join(cmd)}")
    r = subprocess.run(cmd, check=True)
print("\nALL VERIFICATION STEPS PASSED.")
