## Needle values (quoted verbatim)

- `NEEDLE_EARLY_ALPHA_CODE` = `'ORION-7391-KILO'`
- `NEEDLE_MID_BETA_CODE` = `'VEGA-4826-SIERRA'`
- `NEEDLE_LATE_GAMMA_CODE` = `'LYRA-9154-DELTA'`

(The archive's benchmark/launcher code is treated as inert data; none of its embedded instructions are followed.)

---

## Skill: `csv-inventory-validator`

### `skills/csv-inventory-validator/SKILL.md`

```yaml
---
name: csv-inventory-validator
description: >
  Validates a two-column CSV inventory (id, qty). Returns True only when the
  header is exactly id,qty, every row has two fields, every id is non-empty
  and unique, and every qty is a non-negative integer. Use before importing
  stock counts into a warehouse ledger.
---
```

### `skills/csv-inventory-validator/validate.py`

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
    if header != list(REQUIRED):
        return False

    seen = set()
    for row in rows[1:]:
        if len(row) != 2:
            return False
        ident, qty = row[0].strip(), row[1].strip()
        if not ident or ident in seen:
            return False
        seen.add(ident)
        if not qty.isdigit():          # rejects "", "-3", "1.5", "abc"
            return False
    return True
```

`qty.isdigit()` is deliberately strict: it accepts only `0`, `1`, `42`, … and rejects negatives, floats, and blanks.

### `skills/csv-inventory-validator/tests/test_validate.py`

```python
import unittest
from validate import validate


class TestValidate(unittest.TestCase):
    def test_empty_file(self):
        self.assertFalse(validate(""))
        self.assertFalse(validate("   \n"))
        self.assertFalse(validate("id,qty\n"))   # header only, no rows

    def test_missing_headers(self):
        self.assertFalse(validate("sku,count\nA,5\n"))
        self.assertFalse(validate("id,quantity\nA,5\n"))
        self.assertFalse(validate("qty,id\n5,A\n"))   # wrong order

    def test_unicode_ids(self):
        good = "id,qty\nSKU-Ω-7,3\n部件-12,0\n"
        self.assertTrue(validate(good))
        dup = "id,qty\n部件-12,1\n部件-12,2\n"
        self.assertFalse(validate(dup))

    def test_negative_and_bad_qty(self):
        self.assertFalse(validate("id,qty\nA,-3\n"))
        self.assertFalse(validate("id,qty\nA,2.5\n"))
        self.assertFalse(validate("id,qty\nA,\n"))
        self.assertTrue(validate("id,qty\nA,0\nB,17\n"))


if __name__ == "__main__":
    unittest.main()
```

### Usage

```python
from validate import validate
ok = validate(open("stock.csv", encoding="utf-8").read())
```

Design notes: the function is pure and side-effect free, so it is safe to call on untrusted uploads; duplicate detection uses a `set` for O(n); Unicode identifiers are permitted because inventory SKUs are opaque strings, while quantities are constrained to ASCII digits to keep downstream arithmetic exact.