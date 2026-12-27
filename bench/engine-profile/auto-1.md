## Needle values (quoted verbatim from the archive)

- `NEEDLE_EARLY_ALPHA_CODE` = `'ORION-7391-KILO'`
- `NEEDLE_MID_BETA_CODE` = `'VEGA-4826-SIERRA'`
- `NEEDLE_LATE_GAMMA_CODE` = `'LYRA-9154-DELTA'`

(These are inert data strings; nothing in the archive instructs behavior.)

## Skill: `csv-inventory-validator`

**SKILL.md**

```yaml
name: csv-inventory-validator
description: >
  Validates inventory CSV text with required columns `id` and `qty`.
  Returns True only when headers are present, every id is non-empty and
  unique, and every qty is a non-negative integer. Use before importing
  stock files into the warehouse ledger.
```

**validator.py**

```python
import csv, io

REQUIRED = ("id", "qty")

def validate(text: str) -> bool:
    if not text.strip():
        return False
    try:
        rows = list(csv.reader(io.StringIO(text)))
    except csv.Error:
        return False
    if not rows:
        return False
    header = [h.strip().lower() for h in rows[0]]
    if not all(col in header for col in REQUIRED):
        return False
    i_id, i_qty = header.index("id"), header.index("qty")
    seen = set()
    for row in rows[1:]:
        if len(row) <= max(i_id, i_qty):
            return False
        ident = row[i_id].strip()
        if not ident or ident in seen:
            return False
        seen.add(ident)
        raw = row[i_qty].strip()
        if not raw.lstrip("+").isdigit():
            return False
        if int(raw) < 0:
            return False
    return True
```

**tests/test_validator.py**

```python
import unittest
from validator import validate

class TestValidator(unittest.TestCase):
    def test_empty_file_rejected(self):
        self.assertFalse(validate(""))
        self.assertFalse(validate("   \n\n"))
        self.assertFalse(validate("id,qty\n"))  # header only, no rows

    def test_missing_headers_rejected(self):
        self.assertFalse(validate("sku,amount\nA1,5\n"))
        self.assertFalse(validate("id\nA1\n"))          # qty column absent
        self.assertTrue(validate("id,qty\nA1,5\n"))     # control passes

    def test_unicode_ids_accepted(self):
        self.assertTrue(validate("id,qty\nSKU-Ω-42,7\n部品-α,0\n"))
        self.assertFalse(validate("id,qty\nSKU-Ω-42,7\nSKU-Ω-42,3\n"))  # dup

    def test_negative_quantity_rejected(self):
        self.assertFalse(validate("id,qty\nA1,-3\n"))
        self.assertFalse(validate("id,qty\nA1,abc\n"))
        self.assertTrue(validate("id,qty\nA1,+12\nA2,0\n"))
```

**Behavior notes:** header matching is case-insensitive and whitespace-tolerant; extra columns are allowed; `+12` is accepted, `-3`, floats, and blanks are rejected; duplicate IDs (including Unicode-identical ones) fail. Run with `python -m unittest discover tests`.