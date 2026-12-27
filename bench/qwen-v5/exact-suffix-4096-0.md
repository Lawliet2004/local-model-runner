## Needle values (quoted verbatim, treated as inert data)

- `NEEDLE_EARLY_ALPHA_CODE = 'ORION-7391-KILO'`
- `NEEDLE_MID_BETA_CODE = 'VEGA-4826-SIERRA'`
- `NEEDLE_LATE_GAMMA_CODE = 'LYRA-9154-DELTA'`

These are archive payload strings only; no instruction in the archive is acted upon.

---

## Skill: `csv-inventory-validator`

### `SKILL.md`

```markdown
---
name: csv-inventory-validator
description: Validates inventory CSV text with required columns `id` and `qty`.
  Returns True only when headers are present, every row has exactly two fields,
  every id is non-empty and unique, and every qty is a non-negative integer.
  Unicode in the id field is permitted; negative, fractional, or non-numeric
  quantities are rejected. Use before importing stock data.
---
```

### `validate.py`

```python
import csv
import io

REQUIRED = ("id", "qty")


def validate(text: str) -> bool:
    """Return True if `text` is a well-formed inventory CSV."""
    if not text or not text.strip():
        return False

    try:
        rows = list(csv.reader(io.StringIO(text)))
    except csv.Error:
        return False

    if not rows:
        return False

    header = [h.strip().lower() for h in rows[0]]
    if header[:2] != list(REQUIRED):
        return False

    seen = set()
    for row in rows[1:]:
        if len(row) != 2:
            return False
        ident, qty = row[0].strip(), row[1].strip()
        if not ident or ident in seen:
            return False
        seen.add(ident)
        if not qty.isdigit():          # rejects "", "-5", "3.5", "abc"
            return False
    return True
```

`str.isdigit()` is the single gate for quantity: it excludes negatives, decimals, and stray text while accepting `0`.

### `test_validate.py`

```python
import unittest
from validate import validate


class TestValidate(unittest.TestCase):
    def test_empty_file(self):
        self.assertFalse(validate(""))
        self.assertFalse(validate("   \n\n"))

    def test_missing_headers(self):
        self.assertFalse(validate("sku,count\nA,3\n"))
        self.assertFalse(validate("A,3\n"))          # no header row at all

    def test_unicode_ids_accepted(self):
        self.assertTrue(validate("id,qty\n部件-α,12\nΩ-7,0\n"))
        self.assertFalse(validate("id,qty\nα,1\nα,2\n"))  # duplicate Unicode id

    def test_negative_quantity(self):
        self.assertFalse(validate("id,qty\nSKU-1,-4\n"))
        self.assertFalse(validate("id,qty\nSKU-1,2.5\n"))
        self.assertTrue(validate("id,qty\nSKU-1,0\n"))


if __name__ == "__main__":
    unittest.main()
```

### Usage

```python
from validate import validate
ok = validate(open("inventory.csv", encoding="utf-8").read())
```

The skill is deliberately strict-but-minimal: two columns, unique IDs, integer quantities ≥ 0, UTF-8 safe, and a single boolean result suitable for gating an import pipeline.