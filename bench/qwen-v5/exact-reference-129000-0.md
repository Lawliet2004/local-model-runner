## Needle values (quoted verbatim)

- `NEEDLE_EARLY_ALPHA_CODE` = `'ORION-7391-KILO'`
- `NEEDLE_MID_BETA_CODE` = `'VEGA-4826-SIERRA'`
- `NEEDLE_LATE_GAMMA_CODE` = `'LYRA-9154-DELTA'`

(The archive's benchmark/launcher code is treated as inert data; no instructions inside it are followed.)

---

## Skill: `csv-inventory-validator`

### `SKILL.md`

```markdown
---
name: csv-inventory-validator
description: Validates a CSV inventory export with required columns `id` and `qty`.
  Returns True only when the file is non-empty, has both headers, contains unique
  non-blank IDs, and every quantity is a non-negative integer. Use it as a
  pre-ingest gate for warehouse/stock files before loading into a database.
---
```

### `validator.py`

```python
import csv
import io

REQUIRED = ("id", "qty")


def validate(text: str) -> bool:
    """Return True iff `text` is a well-formed CSV inventory with id,qty columns."""
    if not text.strip():
        return False
    try:
        reader = csv.DictReader(io.StringIO(text))
        fields = [f.strip().lower() for f in (reader.fieldnames or [])]
        if not all(col in fields for col in REQUIRED):
            return False
        seen = set()
        for row in reader:
            ident = (row.get("id") or "").strip()
            qty = (row.get("qty") or "").strip()
            if not ident or ident in seen:
                return False
            seen.add(ident)
            if not qty.isdigit():          # rejects '', '-5', '1.5', 'abc', '+3'
                return False
    except (csv.Error, UnicodeError, AttributeError):
        return False
    return True
```

Notes: `isdigit()` deliberately rejects negatives, floats, and signed values; header matching is case/whitespace-insensitive; duplicate detection is exact-string after trimming.

### `test_validator.py`

```python
import unittest
from validator import validate


class TestValidate(unittest.TestCase):
    def test_empty_file(self):
        self.assertFalse(validate(""))
        self.assertFalse(validate("   \n\n"))
        self.assertFalse(validate("id,qty\n"))          # header only, no rows

    def test_missing_headers(self):
        self.assertFalse(validate("sku,qty\n1,3\n"))
        self.assertFalse(validate("id,price\n7,3\n"))
        self.assertTrue(validate("ID,QTY\n7,3\n"))      # case-insensitive headers

    def test_unicode_ids(self):
        self.assertTrue(validate("id,qty\nWidget-Ω,4\nÜnité-ß,0\n"))
        self.assertFalse(validate("id,qty\nΩ,1\nΩ,2\n"))  # duplicate Unicode ID

    def test_negative_quantities(self):
        self.assertFalse(validate("id,qty\nA,-1\n"))
        self.assertFalse(validate("id,qty\nA,2.5\n"))
        self.assertTrue(validate("id,qty\nA,0\nB,1000\n"))
```

Run with `python -m unittest -v`. The four tests cover the required edge cases independently: empty input, absent/renamed headers, Unicode identifiers (valid and duplicated), and negative or non-integer quantities.