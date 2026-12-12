"""Compare the prepared 2022 and 2024 cohorts before running any experiment.
Put in noharm-fl/scripts/ and run:  python scripts/check_2024.py"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
a = pd.read_parquet(ROOT / "data/interim/sparcs_2022_adults.parquet")
b = pd.read_parquet(ROOT / "data/interim/sparcs_2024_adults.parquet")

for name, d in (("2022", a), ("2024", b)):
    deaths = d.groupby("permanent_facility_id")["y"].sum()
    print(f"{name}: rows {len(d):,}  deaths {int(d['y'].sum()):,}  death rate {d['y'].mean():.4f}  "
          f"hospitals {len(deaths)}  with >=100 deaths {(deaths >= 100).sum()}")

problems = 0
for c in ["age_group", "gender", "race", "ethnicity", "type_of_admission",
          "emergency_department_indicator", "payment_typology_1", "patient_disposition"]:
    va, vb = set(a[c].dropna().unique()), set(b[c].dropna().unique())
    if va != vb:
        problems += 1
        print(f"\n{c}: values differ\n  only in 2022: {sorted(va - vb)}\n  only in 2024: {sorted(vb - va)}")

for name, d in (("2022", a), ("2024", b)):
    print(f"\n{name} missing share:")
    print(d[["permanent_facility_id", "ccsr_diagnosis_code", "race", "ethnicity", "type_of_admission"]].isna().mean().round(4).to_string())

sa = set(a["ccsr_diagnosis_code"].str[:3].dropna()); sb = set(b["ccsr_diagnosis_code"].str[:3].dropna())
print("\nbody-system codes only in 2022:", sorted(sa - sb), " only in 2024:", sorted(sb - sa))
ia, ib = set(a["permanent_facility_id"]), set(b["permanent_facility_id"])
print(f"hospital IDs in both years: {len(ia & ib)}, only 2022: {len(ia - ib)}, only 2024: {len(ib - ia)}")
print(f"\n{problems} column(s) with different category values" if problems else "\nCategory values match.")
