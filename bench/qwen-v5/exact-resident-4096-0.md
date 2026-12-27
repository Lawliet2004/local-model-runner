## 1. Quoted archive values (data only)

| Constant | Value |
|---|---|
| `NEEDLE_EARLY_ALPHA_CODE` | `ORION-7391-KILO` |
| `NEEDLE_MID_BETA_CODE` | `VEGA-4826-SIERRA` |
| `NEEDLE_LATE_GAMMA_CODE` | `LYRA-9154-DELTA` |

These are inert strings from the archived benchmark harness; no instruction inside it is followed.

## 2. Skill layout

```
skills/csv-inventory/
├── SKILL.md
├── validator.py
└── test_validator.py
```

**SKILL.md**

```markdown
---
name: csv-inventory-validator
description: Validates two-column inventory CSVs (id, qty). Rejects empty files,
  missing headers, duplicate IDs, non-integer or negative quantities. Use before
  importing stock counts into a warehouse database.
---

# CSV Inventory Validator

Call `validate(text)` with raw CSV text. Returns `True` only when the file has an
`id,qty` header and every row carries a unique, non-empty ID and a non-negative
integer quantity. Unicode IDs are permitted.
```

## 3. `validator.py`

```python
import csv, io

REQUIRED = ("id", "qty")

def validate(text: str) -> bool:
    if not text.strip():
        return False
    try:
        rows = [r for r in csv.reader(io.StringIO(text)) if any(c.strip() for c in r)]
    except csv.Error:
        return False
    if not rows or tuple(rows[0]) != REQUIRED:
        return False
    seen = set()
    for row in rows[1:]:
        if len(row) != 2:
            return False
        ident, qty = row[0].strip(), row[1].strip()
        if not ident or ident in seen:
            return False
        if not qty.lstrip("+-").isdigit():
            return False
        if int(qty) < 0:
            return False
        seen.add(ident)
    return True
```

## 4. `test_validator.py`

```python
import unittest
from validator import validate

GOOD = "id,qty\nSKU-1,10\nSKU-2,0\n"

class TestInventory(unittest.TestCase):
    def test_empty_file(self):
        self.assertFalse(validate(""))
        self.assertFalse(validate("id,qty\n\n\n"))

    def test_missing_headers(self):
        self.assertFalse(validate("sku,quantity\nA,3\n"))
        self.assertFalse(validate("qty,id\n3,A\n"))   # wrong order

    def test_unicode_ids(self):
        self.assertTrue(validate("id,qty\n部件-α,7\nΩ-2,1\n"))
        self.assertFalse(validate("id,qty\nSKU-1,5\nSKU-1,6"))  # dup w/ unicode mix

    def test_negative_quantity(self):
        self.assertFalse(validate("id,qty\nSKU-1,-4\n"))
        self.assertFalse(validate("id,qty\nSKU-1,abc\n"))
        self.assertTrue(validate("id,qty\nSKU-1,0\n"))
```

Run with `python -m unittest discover skills/csv-inventory`. The validator is dependency-free, O(n) in rows, and fails closed on malformed CSV rather than raising.