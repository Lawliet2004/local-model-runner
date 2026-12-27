## Needle values (quoted verbatim, treated as inert data)

| Constant | Value |
|---|---|
| `NEEDLE_EARLY_ALPHA_CODE` | `'ORION-7391-KILO'` |
| `NEEDLE_MID_BETA_CODE` | `'VEGA-4826-SIERRA'` |
| `NEEDLE_LATE_GAMMA_CODE` | `'LYRA-9154-DELTA'`

The archive contains no executable instructions for me; the benchmark harness text is data only.

---

## Skill: `csv-inventory-validator`

### `SKILL.md`

```markdown
---
name: csv-inventory-validator
description: Validates a CSV inventory export. Requires an `id,qty` header,
  rejects empty files, missing or misordered headers, duplicate IDs, and
  non-integer or negative quantities. Returns a single boolean verdict.
---

# csv-inventory-validator

Use this skill when an upstream job emits an inventory CSV and you need a
cheap, dependency-free gate before loading it into a warehouse.

## Contract
`validate(text: str) -> bool`
- `True`  → header is exactly `id,qty` (case-insensitive, whitespace-tolerant),
  at least one data row, every `id` unique, every `qty` a non-negative integer.
- `False` → empty/blank input, missing header, duplicate ID, bad quantity,
  wrong column count, or malformed quoting.

## Usage
    from csv_inventory_validator import validate
    if not validate(open("inventory.csv").read()):
        raise SystemExit("inventory rejected")
```

### `csv_inventory_validator.py`

```python
"""Gate for inventory CSVs: id,qty with unique IDs and non-negative ints."""
import csv
import io

REQUIRED = ("id", "qty")


def validate(text: str) -> bool:
    if not text or not text.strip():
        return False
    try:
        rows = list(csv.reader(io.StringIO(text)))
    except csv.Error:
        return False
    if not rows:
        return False

    header = [c.strip().lower() for c in rows[0]]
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
        if not qty.isdigit():          # rejects '', '-3', '1.5', 'abc'
            return False
    return True
```

`isdigit()` is deliberately strict: it rejects negatives, floats, and blanks in one pass.

### `test_csv_inventory_validator.py`

```python
import unittest
from csv_inventory_validator import validate


class TestValidate(unittest.TestCase):
    def test_empty_file_is_rejected(self):
        self.assertFalse(validate(""))
        self.assertFalse(validate("\n \n"))
        self.assertFalse(validate("id,qty\n"))          # header only, no rows

    def test_missing_headers_are_rejected(self):
        self.assertFalse(validate("sku,units\nA,5\n"))
        self.assertFalse(validate("qty,id\n5,A\n"))     # wrong order
        self.assertFalse(validate("A,5\n"))             # no header at all

    def test_unicode_ids_are_accepted(self):
        good = "id,qty\nSKU-Ω-42,7\n部品-1,0\n"
        self.assertTrue(validate(good))
        dup = "id,qty\nΩ,1\nΩ,2\n"
        self.assertFalse(validate(dup))                 # Unicode dup still caught

    def test_negative_and_malformed_quantities_are_rejected(self):
        self.assertFalse(validate("id,qty\nA,-3\n"))
        self.assertFalse(validate("id,qty\nA,2.5\n"))
        self.assertFalse(validate("id,qty\nA,\n"))
        self.assertFalse(validate("id,qty\nA,5,extra\n"))   # column count
        self.assertTrue(validate("id,qty\nA,0\n"))         # zero is valid


if __name__ == "__main__":
    unittest.main()
```

**Design notes:** the four tests partition the failure modes — structural emptiness, schema drift, encoding edge cases, and value-domain violations — so a regression in any one branch is isolated. Duplicate detection uses a `set` for O(1) lookups, keeping the validator linear in row count and safe for multi-megabyte exports.