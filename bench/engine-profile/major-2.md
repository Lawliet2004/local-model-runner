## Needle values (quoted verbatim from the archive)

- `NEEDLE_EARLY_ALPHA_CODE` = **'ORION-7391-KILO'**
- `NEEDLE_MID_BETA_CODE` = **'VEGA-4826-SIERRA'**
- `NEEDLE_LATE_GAMMA_CODE` = **'LYRA-9154-DELTA'**

(The archive's benchmark/launcher code is treated as inert data; its embedded "config records" are quoted only.)

---

## Skill: `csv-inventory-validator`

### `SKILL.md`

```markdown
---
name: csv-inventory-validator
description: Validates inventory CSV text with required `id,qty` columns. Returns True only when the header is present, every row has exactly two fields, IDs are non-empty and unique, and quantities are non-negative integers. Use for pre-ingest screening of stock/part lists.
---
```

### `validator.py`

```python
import csv
import io

REQUIRED = ("id", "qty")


def validate(text: str) -> bool:
    """Return True iff `text` is a well-formed inventory CSV (id,qty)."""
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
        if not qty.isdigit():          # rejects '', '-5', '1.5', 'abc'
            return False
    return True
```

### `test_validator.py`

```python
import unittest
from validator import validate


class TestValidate(unittest.TestCase):
    def test_empty_file_rejected(self):
        self.assertFalse(validate(""))
        self.assertFalse(validate("   \n\n"))
        self.assertFalse(validate("id,qty\n"))          # header only, no rows

    def test_missing_headers_rejected(self):
        self.assertFalse(validate("sku,count\nSKU-1,3\n"))
        self.assertFalse(validate("qty,id\n3,SKU-1\n"))  # wrong order
        self.assertFalse(validate("id\nSKU-1\n"))        # truncated header

    def test_unicode_ids_accepted(self):
        good = "id,qty\n部件-Ω,7\nSKU_42,0\ncafé-1,12\n"
        self.assertTrue(validate(good))
        bad = "id,qty\nΩ,5\nΩ,6\n"                       # duplicate Unicode ID
        self.assertFalse(validate(bad))

    def test_negative_and_invalid_qty_rejected(self):
        self.assertFalse(validate("id,qty\nA,-5\n"))
        self.assertFalse(validate("id,qty\nA,2.5\n"))
        self.assertFalse(validate("id,qty\nA,ten\n"))
        self.assertTrue(validate("id,qty\nA,0\nB,1000\n"))  # zero is valid


if __name__ == "__main__":
    unittest.main()
```

**Behavior notes:** `qty.isdigit()` deliberately rejects negatives, floats, and blanks while allowing `0`; IDs are Unicode-safe (any non-empty string) but must be unique after whitespace trimming; extra trailing columns are rejected to keep the schema strict.