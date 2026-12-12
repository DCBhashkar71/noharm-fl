"""Point a COPY of the repository at the 2024 cohort. Never run this in the original folder.
Run from inside the copy (folder name must contain 2024):  python scripts/retarget_2024.py"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
assert "2024" in ROOT.name, f"refusing: '{ROOT.name}' does not look like the 2024 copy"
OLD, NEW = "sparcs_2022_adults", "sparcs_2024_adults"
skip = {"run_temporal.py", "check_2024.py", "retarget_2024.py", "compare_years.py", "prepare_data.py", "verify_data.py"}

for f in sorted((ROOT / "scripts").glob("*.py")):
    if f.name in skip:
        continue
    s = f.read_text(encoding="utf-8")
    if OLD in s:
        f.write_text(s.replace(OLD, NEW), encoding="utf-8")
        print("updated", f.name)

f = ROOT / "src/noharm_fl/data/features.py"
f.write_text(f.read_text(encoding="utf-8").replace(OLD, NEW, 1), encoding="utf-8")   # first one is load()
print("updated features.py (load only)")

# keep the authors' 2022 results apart so nothing mixes with the 2024 results
old, new = ROOT / "outputs/tables", ROOT / "outputs/tables_2022_reference"
if old.exists() and not new.exists():
    old.rename(new)
old.mkdir(parents=True, exist_ok=True)
print("2024 results will be written to outputs/tables/")
