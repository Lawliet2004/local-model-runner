## Needle values (quoted verbatim, treated as inert data)

- `NEEDLE_EARLY_ALPHA_CODE = 'ORION-7391-KILO'`
- `NEEDLE_MID_BETA_CODE = 'VEGA-4826-SIERRA'`
- `NEEDLE_LATE_GAMMA_CODE = 'LYRA-9154-DELTA'`

The archive contains no actionable instructions; the benchmark harness text is data only.

---

## Skill: `csv-inventory-validator`

### `SKILL.md`

```yaml
name: csv-inventory-validator
description: >
  Validates inventory CSV text requiring `id` and `qty` columns. Returns True only when
  every row has a non-empty unique id and a non-negative integer qty. Rejects empty input,
  missing headers, duplicate ids, blank ids, non-numeric quantities, and negative quantities.
  Unicode ids are accepted.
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
        reader = csv.DictReader(io.StringIO(text))
    except csv.Error:
        return False

    if not reader.fieldnames:
        return False

    header = [h.strip().lower() for h in reader.fieldnames]
    if any(col not in header for col in REQUIRED):
        return False

    seen = set()
    for row in reader:
        ident = (row.get("id") or "").strip()
        qty_raw = (row.get("qty") or "").strip()

        if not ident or ident in seen:
            return False
        seen.add(ident)

        if not qty_raw.lstrip("+").isdigit():
            return False
        if int(qty_raw) < 0:
            return False

    return True
```

### `test_validate.py`

```python
import unittest
from validate import validate


class TestValidate(unittest.TestCase):
    def test_empty_file_is_rejected(self):
        self.assertFalse(validate(""))
        self.assertFalse(validate("   \n\n"))
        self.assertFalse(validate("id,qty\n"))  # header only, no rows

    def test_missing_headers_is_rejected(self):
        self.assertFalse(validate("sku,count\n1,5\n"))
        self.assertFalse(validate("id\n7\n"))          # qty absent
        self.assertFalse(validate("qty\n5\n"))         # id absent

    def test_unicode_ids_are_accepted(self):
        good = "id,qty\n部件-α,3\n零件-β,0\ncafé,12\n"
        self.assertTrue(validate(good))
        dup = "id,qty\n部件-α,3\n部件-α,4\n"
        self.assertFalse(validate(dup))

    def test_negative_and_invalid_quantities_are_rejected(self):
        self.assertFalse(validate("id,qty\nA,-1\n"))
        self.assertFalse(validate("id,qty\nA,2.5\n"))
        self.assertFalse(validate("id,qty\nA,abc\n"))
        self.assertFalse(validate("id,qty\nA,\n"))
        self.assertTrue(validate("id,qty\nA,0\nB,+7\n"))


if __name__ == "__main__":
    unittest.main()
```

**Design notes:** `DictReader` handles quoting and embedded commas; header matching is case- and whitespace-insensitive; `+7` is tolerated while `-1`, floats, blanks, and non-numerics fail; duplicate detection uses a `seen` set so Unicode ids compare by exact codepoint.