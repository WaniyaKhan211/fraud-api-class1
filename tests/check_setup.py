"""Run:  python tests/check_setup.py"""
import importlib
import sys

print("Python", sys.version.split()[0], "| inside a virtual environment:", sys.prefix != sys.base_prefix)
ok = sys.version_info >= (3, 10)
for name in ["pandas", "sklearn", "xgboost", "joblib", "fastapi", "uvicorn", "requests"]:
    try:
        print(f"  OK  {name} {importlib.import_module(name).__version__}")
    except Exception as error:
        ok = False
        print(f"  FAILED  {name}: {error}")
print("Setup looks good" if ok else "Fix the items above (Python must be 3.10 or newer)")
sys.exit(0 if ok else 1)
