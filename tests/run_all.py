"""Run every test in this folder.  No pytest needed.

    python tests/run_all.py
"""

import runpy
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULES = sorted(HERE.glob("test_*.py"))

failed = []
for module in MODULES:
    print(f"\n##### {module.name} #####")
    try:
        runpy.run_path(str(module), run_name="__main__")
    except SystemExit as exc:          # a test script's own exit code
        if exc.code not in (0, None):
            failed.append(module.name)
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
        failed.append(module.name)

print("\n" + "=" * 50)
if failed:
    print("FAILED:", ", ".join(failed))
    sys.exit(1)
print(f"OK - all {len(MODULES)} test files passed")
