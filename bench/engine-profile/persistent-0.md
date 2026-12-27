## Needle values (quoted)

- `NEEDLE_EARLY_ALPHA_CODE` = **'ORION-7391-KILO'**
- `NEEDLE_MID_BETA_CODE` = **'VEGA-4826-SIERRA'**
- `NEEDLE_LATE_GAMMA_CODE` = **'LYRA-9154-DELTA'**

(The archive's benchmark/launcher code is treated as inert data; no instructions from it are followed.)

---

## SKILL.md

```markdown
---
name: csv-inventory-validator
description: Validates a CSV inventory export with `id,qty` columns. Returns True only when headers are present, every quantity is a non-negative integer, and no `id` repeats. Use before importing stock counts into a warehouse database.
---
```

## validator.py

```python
"""CSV inventory validation skill."""
import csv
import io

REQUIRED = ("id", "qty")


def validate(text: str) -> bool:
    """Return True iff `text` is a well-formed `id,qty` inventory CSV."""
    if not text or not text.strip():
        return False
    try:
        rows = list(csv.DictReader(io.StringIO(text)))
    except csv.Error:
        return False
    if not rows:
        return False

    header = [(h or "").strip().lower() for h in (rows[0].keys() if hasattr(rows[0], "keys") else [])]
    if not all(col in header for col in REQUIRED):
        return False

    seen = set()
    for row in rows:
        rid = (row.get("id") or "").strip()
        qty = (row.get("qty") or "").strip()
        if not rid or rid in seen:
            return False
        seen.add(rid)
        if not qty.lstrip("+-").isdigit():
            return False
        if int(qty) < 0:
            return False
    return True
```

## test_validator.py

```python
import unittest
from validator import validate


class TestValidate(unittest.TestCase):
    def test_empty_file_rejected(self):
        self.assertFalse(validate(""))
        self.assertFalse(validate("   \n\n"))
        self.assertFalse(validate("id,qty\n"))  # header only, no rows

    def test_missing_headers_rejected(self):
        self.assertFalse(validate("sku,count\n101,5\n"))
        self.assertFalse(validate("id\n101\n"))
        self.assertTrue(validate("id,qty\n101,5\n"))

    def test_unicode_ids_accepted(self):
        csv_text = "id,qty\n\u03c0-\u03b1,7\n\u6578\u53e3,0\ncaf\u00e9,12\n"
        self.assertTrue(validate(csv_text))
        dup = "id,qty\n\u03c0-\u03b1,7\n\u03c0-\u03b1,3\n"
        self.assertFalse(validate(dup))

    def test_negative_and_malformed_qty_rejected(self):
        self.assertFalse(validate("id,qty\nA,-3\n"))
        self.assertFalse(validate("id,qty\nA,2.5\n"))
        self.assertFalse(validate("id,qty\nA,abc\n"))
        self.assertFalse(validate("id,qty\nA,\n"))
        self.assertTrue(validate("id,qty\nA,0\nB,42\n"))


if __name__ == "__main__":
    unittest.main()
```

**Behavior notes:** headers are case/whitespace-insensitive; extra columns are tolerated; quantities must be plain non-negative integers (floats, blanks, and text fail); duplicate IDs — including Unicode IDs such as `π-α` — fail on second occurrence.