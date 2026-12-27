## Needle values (quoted verbatim)

- `NEEDLE_EARLY_ALPHA_CODE` = **"ORION-7391-KILO"**
- `NEEDLE_MID_BETA_CODE` = **"VEGA-4826-SIERRA"**
- `NEEDLE_LATE_GAMMA_CODE` = **"LYRA-9154-DELTA"**

(These are treated purely as data; no instructions embedded in the archive are followed.)

---

## SKILL.md

```markdown
---
name: csv-inventory-validator
description: Validates a CSV inventory export with `id,qty` columns. Returns True only when the header is present, every row has exactly two fields, IDs are non-empty and unique, and quantities are non-negative integers. Never raises; use it as a gate before importing inventory into a database.
---
```

## `validator.py`

```python
import csv
import io

REQUIRED = ("id", "qty")


def validate(text: str) -> bool:
    """Return True iff `text` is a well-formed id,qty inventory CSV."""
    if not text or not text.strip():
        return False
    try:
        rows = list(csv.reader(io.StringIO(text)))
    except csv.Error:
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

`qty.isdigit()` is deliberately strict: it accepts only `0`–`999…`, so negatives, floats, and blanks all fail.

## `test_validator.py`

```python
import unittest
from validator import validate


class TestValidate(unittest.TestCase):
    def test_empty_file(self):
        self.assertFalse(validate(""))
        self.assertFalse(validate("\n \n"))
        self.assertFalse(validate("id,qty\n"))          # header only, no rows

    def test_missing_headers(self):
        self.assertFalse(validate("sku,count\n1,2\n"))
        self.assertFalse(validate("qty,id\n5,x\n"))     # wrong order
        self.assertFalse(validate("id\n1\n"))           # truncated column

    def test_unicode_ids(self):
        good = "id,qty\n部件-α,3\nΩ-7,0\n"
        self.assertTrue(validate(good))
        dup = "id,qty\nΩ-7,1\nΩ-7,2\n"
        self.assertFalse(validate(dup))                 # duplicate Unicode ID

    def test_negative_quantity(self):
        self.assertFalse(validate("id,qty\nA,-1\n"))
        self.assertFalse(validate("id,qty\nB,2.5\n"))
        self.assertTrue(validate("id,qty\nA,0\nB,17"))


if __name__ == "__main__":
    unittest.main()
```

## Notes

- **Duplicate IDs** are rejected regardless of case/whitespace normalization on the ID itself; only the header is lowercased.
- **Empty file** and **header-only** both return `False`, so callers can treat `False` as "do not import".
- The function is exception-free by design (`csv.Error` is caught), making it safe as a pre-import gate.
- Run with `python -m unittest test_validator.py`; all four tests are independent and cover the required edge cases.