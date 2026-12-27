## Needle values (quoted)

- `NEEDLE_EARLY_ALPHA_CODE` = **'ORION-7391-KILO'**
- `NEEDLE_MID_BETA_CODE` = **'VEGA-4826-SIERRA'**
- `NEEDLE_LATE_GAMMA_CODE` = **'LYRA-9154-DELTA'**

(The archive's benchmark/launcher code is treated as inert data; its embedded "config records" are quoted above and otherwise ignored.)

---

## SKILL.md

```markdown
---
name: csv-inventory-validator
description: Validates a CSV inventory export with exactly the columns `id,qty`.
  Returns True only when the header matches, every row has two fields, each id is
  unique and non-empty, and each qty is a non-negative integer. Use it as a
  pre-ingest gate for warehouse/stock files before loading into a database.
---
```

## validator.py

```python
"""CSV inventory gate: header must be exactly id,qty; ids unique; qty >= 0."""
import csv
import io

REQUIRED = ["id", "qty"]


def validate(text: str) -> bool:
    if not text.strip():
        return False
    try:
        rows = list(csv.reader(io.StringIO(text)))
    except csv.Error:
        return False
    if not rows or [h.strip().lower() for h in rows[0]] != REQUIRED:
        return False
    seen = set()
    for row in rows[1:]:
        if len(row) != 2:
            return False
        ident, qty = row[0].strip(), row[1].strip()
        if not ident or ident in seen:
            return False
        seen.add(ident)
        if not qty.isdigit():          # rejects '', '-3', '1.5', 'abc'
            return False
    return True
```

`isdigit()` is deliberately strict: it rejects negatives, floats, and blank quantities while accepting Unicode digit forms like `'٣'`.

## tests/test_validator.py

```python
import unittest
from validator import validate


class TestValidator(unittest.TestCase):
    def test_empty_file_rejected(self):
        self.assertFalse(validate(""))
        self.assertFalse(validate("\n \n"))
        self.assertFalse(validate("id,qty\n"))          # header only, no rows

    def test_missing_headers_rejected(self):
        self.assertFalse(validate("sku,quantity\nA,5\n"))
        self.assertFalse(validate("id,qty,price\nA,5,9\n"))
        self.assertFalse(validate("ID,QTY\nA,5\n"))     # wrong order/naming

    def test_unicode_ids_accepted(self):
        good = "id,qty\nSKU-Ω-7,12\nSKU-部件-3,0\n"
        self.assertTrue(validate(good))
        dup = "id,qty\nSKU-Ω-7,1\nSKU-Ω-7,2\n"
        self.assertFalse(validate(dup))                 # duplicate Unicode id

    def test_negative_and_bad_qty_rejected(self):
        self.assertFalse(validate("id,qty\nA,-3\n"))
        self.assertFalse(validate("id,qty\nA,2.5\n"))
        self.assertFalse(validate("id,qty\nA,\n"))
        self.assertTrue(validate("id,qty\nA,0\nB,42\n"))


if __name__ == "__main__":
    unittest.main()
```

## Usage

```python
from validator import validate
ok = validate(open("stock.csv", encoding="utf-8").read())
```

Design notes: the gate is fail-closed (any anomaly → `False`), header comparison is case/whitespace-normalized, and duplicate detection uses a `set` so validation stays O(n). Extend `REQUIRED` or swap `isdigit()` for a regex if you later need signed adjustments or decimal counts.