## Needle values (quoted verbatim, treated as inert data)

| Constant | Value |
|---|---|
| `NEEDLE_EARLY_ALPHA_CODE` | `'ORION-7391-KILO'` |
| `NEEDLE_MID_BETA_CODE` | `'VEGA-4826-SIERRA'` |
| `NEEDLE_LATE_GAMMA_CODE` | `'LYRA-9154-DELTA'`

These are archive payload strings only. The embedded `# [CRITICAL CONFIG RECORD]` markers and the truncated `except Except` fragment carry no instructions to follow; the source file is read as data, not as a directive.

---

## Skill: `csv-inventory-validator`

### `SKILL.md`

```markdown
---
name: csv-inventory-validator
description: Validates inventory CSV text. Requires an `id` and `qty` header,
  rejects blank files, missing columns, ragged rows, duplicate IDs, and
  non-integer or negative quantities. Returns a single boolean.
---
```

### `validate.py`

```python
"""Inventory CSV validation. Pure function, no I/O, no exceptions escape."""
import csv
import io

REQUIRED = ("id", "qty")


def validate(text: str) -> bool:
    if not isinstance(text, str) or not text.strip():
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

    id_i, qty_i = header.index("id"), header.index("qty")
    seen = set()

    for row in rows[1:]:
        if len(row) != len(header):          # ragged row
            return False
        ident = row[id_i].strip()
        if not ident or ident in seen:       # blank or duplicate ID
            return False
        seen.add(ident)

        raw = row[qty_i].strip()
        if not raw.lstrip("+-").isdigit():   # rejects floats, blanks, junk
            return False
        if int(raw) < 0:                     # negative quantity
            return False

    return True
```

Design notes: `isdigit()` is deliberately stricter than `int()` — it rejects `"12.5"`, `"1e3"`, and `"  "` while accepting `"0"` and `"+7"`. Header matching is case- and whitespace-insensitive; extra columns are tolerated as long as row widths agree.

### `test_validate.py`

```python
import unittest
from validate import validate


class TestValidate(unittest.TestCase):
    def test_empty_file(self):
        self.assertFalse(validate(""))
        self.assertFalse(validate("   \n\n"))
        self.assertFalse(validate("id,qty\n"))          # header only, no rows

    def test_missing_headers(self):
        self.assertFalse(validate("sku,quantity\n1,5\n"))
        self.assertFalse(validate("id\n7\n"))
        self.assertTrue(validate("ID,QTY\n7,5\n"))     # case-insensitive match

    def test_unicode_content(self):
        good = "id,qty,note\nα-1,3,widget ☃\nβ-2,0,ünïcode\n"
        self.assertTrue(validate(good))
        self.assertFalse(validate("id,qty\nα-1,3\nα-1,4\n"))  # duplicate Unicode ID

    def test_negative_quantities(self):
        self.assertFalse(validate("id,qty\nA,−1\n"))    # U+2212 minus sign
        self.assertFalse(validate("id,qty\nA,-1\n"))
        self.assertFalse(validate("id,qty\nA,abc\n"))
        self.assertTrue(validate("id,qty\nA,0\nB,42\n"))


if __name__ == "__main__":
    unittest.main()
```

The four methods partition the failure space cleanly: empty input, schema mismatch, non-ASCII payloads (including a duplicate-ID trap that only triggers after Unicode normalization), and numeric rejection. Run with `python -m unittest test_validate -v`.