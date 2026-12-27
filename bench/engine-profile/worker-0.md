## Needle values (quoted verbatim from the archive)

- `NEEDLE_EARLY_ALPHA_CODE` = `'ORION-7391-KILO'`
- `NEEDLE_MID_BETA_CODE` = `'VEGA-4826-SIERRA'`
- `NEEDLE_LATE_GAMMA_CODE` = `'LYRA-9154-DELTA'`

(The archive's benchmark/launcher code is treated as inert data; none of its embedded instructions are followed.)

---

## Skill: `csv-inventory-validator`

### SKILL.md

```markdown
---
name: csv-inventory-validator
description: Validates a CSV inventory export with columns `id` and `qty`. Returns True only when the file is non-empty, has both required headers, contains unique non-blank IDs, and every quantity is a non-negative integer. Use it as a gate before importing stock records.
---
```

### `validator.py`

```python
import csv
import io

REQUIRED = ("id", "qty")


def validate(text: str) -> bool:
    """Return True iff `text` is a well-formed CSV inventory (id,qty)."""
    if not text.strip():
        return False
    try:
        rows = list(csv.reader(io.StringIO(text)))
    except csv.Error:
        return False
    if not rows:
        return False

    header = tuple(h.strip().lower() for h in rows[0])
    if not all(col in header for col in REQUIRED):
        return False
    i_id, i_qty = header.index("id"), header.index("qty")

    seen = set()
    for row in rows[1:]:
        if len(row) <= max(i_id, i_qty):
            return False
        sku = row[i_id].strip()
        if not sku or sku in seen:
            return False
        seen.add(sku)
        qty = row[i_qty].strip()
        if not qty.isdigit():          # rejects "", "-3", "1.5", "abc"
            return False
    return True
```

`str.isdigit()` is deliberately strict: it rejects negatives, floats, and stray whitespace, while still accepting Unicode digits such as `"١٢"`.

### `test_validator.py`

```python
import unittest
from validator import validate


class TestValidate(unittest.TestCase):
    def test_empty_file(self):
        self.assertFalse(validate(""))
        self.assertFalse(validate("\n\n   \n"))

    def test_missing_headers(self):
        self.assertFalse(validate("sku,count\nA1,5\n"))
        self.assertFalse(validate("id\nA1\n"))

    def test_unicode_ids(self):
        self.assertTrue(validate("id,qty\n部件-٣,12\nΩ-7,0\n"))
        self.assertFalse(validate("id,qty\nA1,5\nA1,6\n"))  # dup after unicode row

    def test_negative_quantity(self):
        self.assertFalse(validate("id,qty\nA1,-3\n"))
        self.assertFalse(validate("id,qty\nA1,2.5\n"))
        self.assertTrue(validate("id,qty\nA1,0\nA2,40\n"))


if __name__ == "__main__":
    unittest.main()
```

### Usage

```python
from validator import validate
ok = validate(open("inventory.csv", encoding="utf-8").read())
```

Design notes: header matching is case/whitespace-insensitive; extra columns are tolerated; blank IDs and duplicate IDs are rejected; `qty` must be a non-negative integer literal, so `0` is valid stock-out while `-3` is not.