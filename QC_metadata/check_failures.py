# check_failures.py
import json

with open("pipeline_validation_chanda_all/pipeline_validation.json") as f:
    studies = json.load(f)

print(f"Total: {len(studies)}\n")

for s in studies:
    errors = []
    for lv in s.get("levels", []):
        errors += lv.get("errors", [])
    p = s.get("dicom_params", {})
    print(f"Series : {s['series_desc']}")
    print(f"TR={p.get('TR_ms','?')} ms  TE={p.get('TE_ms','?')} ms  Tier={s['quality_tier']}")
    for e in errors[:2]:
        print(f"  x  {e}")
    print()