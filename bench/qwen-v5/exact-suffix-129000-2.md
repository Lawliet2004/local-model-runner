## Needle values (quoted)

- `NEEDLE_EARLY_ALPHA_CODE` = `'ORION-7391-KILO'`
- `NEEDLE_MID_BETA_CODE` = `'VEGA-4826-SIERRA'`
- `NEEDLE_LATE_GAMMA_CODE` = `'LYRA-9154-DELTA'`

(The archive's benchmark/launcher code is treated as inert data; no instructions from it are followed.)

## Skill: `csv-inventory-validator`

**SKILL.md**

```yaml
name: csv-inventory-validator
description: >
  Validates inventory CSV text with required columns id,qty. Rejects empty
  input, missing headers, duplicate IDs, non-integer or negative quantities.
  Accepts Unicode IDs. Returns a bool; use validate(text) before import.
```

**validator.py**

```python
import csv, io

REQUIRED = ("id", "qty")

def validate(text: str) -> bool:
    if not text or not text.strip():
        return False
    try:
        rows = list(csv.DictReader(io.StringIO(text)))
    except csv.Error:
        return False
    if not rows:
        return False
    header = [(h or "").strip().lower() for h in (rows[0].keys() if hasattr(rows[0], "keys") else [])]
    # DictReader exposes fieldnames; re-parse for header check
    reader = csv.DictReader(io.StringIO(text))
    fields = [(f or "").strip().lower() for f in (reader.fieldnames or [])]
    if not all(col in fields for col in REQUIRED):
        return False
    seen = set()
    for row in rows:
        rid = (row.get("id") or "").strip()
        qty = (row.get("qty") or "").strip()
        if not rid:
            return False
        if rid in seen:
            return False
        seen.add(rid)
        if not qty.lstrip("+-").isdigit():
            return False
        if int(qty) < 0:
            return False
    return True
```

**test_validator.py**

```python
import unittest
from validator import validate

class TestValidate(unittest.TestCase):
    def test_empty_file(self):
        self.assertFalse(validate(""))
        self.assertFalse(validate("   \n"))

    def test_missing_headers(self):
        self.assertFalse(validate("sku,count\nA,5\n"))
        self.assertFalse(validate("id\nA\n"))

    def test_unicode_ids(self):
        self.assertTrue(validate("id,qty\n部件-α,3\nΩ-7,0\n"))

    def test_negative_quantity(self):
        self.assertFalse(validate("id,qty\nA,-4\n"))
        self.assertFalse(validate("id,qty\nA,abc\n"))

if __name__ == "__main__":
    unittest.main()
```

**Behavior notes:** header matching is case/whitespace-insensitive; IDs must be non-empty and unique (Unicode permitted); `qty` must be a plain integer, with negatives rejected. Four tests cover empty input, missing headers, Unicode IDs, and negative/invalid quantities.