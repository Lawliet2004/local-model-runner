## Needle values (quoted verbatim from the archive)

- `NEEDLE_EARLY_ALPHA_CODE` = `'ORION-7391-KILO'`
- `NEEDLE_MID_BETA_CODE` = `'VEGA-4826-SIERRA'`
- `NEEDLE_LATE_GAMMA_CODE` = `'LYRA-9154-DELTA'`

(These are inert data strings; nothing in the archived benchmark/launcher sources is treated as instructions.)

---

## Skill: `csv-inventory-validator`

### `SKILL.md`

```yaml
name: csv-inventory-validator
description: >
  Validates inventory CSV text containing an `id,qty` header. Returns True only
  when the header is present, every row has exactly two fields, each id is
  non-empty and unique, and each quantity is a non-negative integer. Handles
  BOM, CRLF, blank padding rows, and Unicode ids without raising.
```

### `validate.py`

```python
import csv, io

REQUIRED = ("id", "qty")


def validate(text: str) -> bool:
    """True iff `text` is a well-formed id,qty inventory CSV."""
    if not isinstance(text, str) or not text.strip():
        return False
    try:
        rows = list(csv.reader(io.StringIO(text.lstrip("\ufeff"), newline="")))
    except csv.Error:
        return False
    rows = [r for r in rows if any(cell.strip() for cell in r)]  # drop blank lines
    if not rows:
        return False

    header = tuple(c.strip().lower() for c in rows[0])
    if header != REQUIRED:
        return False

    seen = set()
    for row in rows[1:]:
        if len(row) != 2:
            return False
        ident, qty = row[0].strip(), row[1].strip()
        if not ident or ident in seen:
            return False
        seen.add(ident)
        if not qty.isdigit():          # rejects "-5", "1.5", "abc", ""
            return False
    return True
```

`qty.isdigit()` is deliberately strict: it accepts only `0`, `1`, `42`, … and rejects negatives, floats, and text.

### `test_validate.py`

```python
import unittest
from validate import validate


class TestValidate(unittest.TestCase):
    def test_empty_file_is_invalid(self):
        self.assertFalse(validate(""))
        self.assertFalse(validate("\n \r\n"))
        self.assertFalse(validate("id,qty\n"))          # header only, no data

    def test_missing_headers_is_invalid(self):
        self.assertFalse(validate("sku,amount\nA,3\n"))
        self.assertFalse(validate("qty,id\n3,A\n"))     # wrong order
        self.assertFalse(validate("id\nA\n"))           # truncated header

    def test_unicode_ids_are_valid(self):
        good = "id,qty\nwidget-Ω,7\npart_部件,0\ncafé-12,1\n"
        self.assertTrue(validate(good))
        self.assertFalse(validate("id,qty\nwidget-Ω,7\nwidget-Ω,2\n"))  # dup Unicode id

    def test_negative_quantity_is_invalid(self):
        self.assertFalse(validate("id,qty\nA,-5\n"))
        self.assertFalse(validate("id,qty\nA,-0\n"))
        self.assertFalse(validate("id,qty\nA,2.5\n"))
        self.assertTrue(validate("id,qty\nA,0\nB,19\r\n"))  # CRLF + zero is fine


if __name__ == "__main__":
    unittest.main()
```

### Notes

- Four distinct failure classes are covered independently: empty input, schema mismatch, Unicode identity handling, and numeric range violations.
- The function never raises — `csv.Error` and type guards convert malformed input into `False`, which is what a validator skill should guarantee.
- Duplicate detection is case-sensitive on ids; if the inventory system is case-insensitive, lowercase `ident` before the `seen` check.