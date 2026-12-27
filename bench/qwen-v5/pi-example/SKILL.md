---
name: csv-inventory
description: Validate CSV inventory files with an id and qty column, rejecting negative quantities, duplicate ids, missing data rows, and malformed rows. Use when checking stock lists, warehouse exports, or any CSV where quantities must be non-negative integers and item ids must be unique.
---

# CSV Inventory Skill

Validates CSV inventory text using `validator.py`'s `validate()` function. Parsing uses Python's `csv` module, so quoted fields (e.g. `"a,b"` as a single id) are handled correctly.

## Rules enforced

- Header row plus at least one data row required.
- `id` and `qty` columns must exist (case-insensitive).
- Every data row must match the header's field count.
- `id` values must be non-empty and unique.
- `qty` values must be non-negative integers (no negatives, decimals, or blanks).

## Usage

```python
from validator import validate

with open("inventory.csv") as f:
    text = f.read()

if validate(text):
    print("Inventory CSV is valid")
else:
    print("Inventory CSV is invalid")
```

Run the bundled tests without editing `check.py`:

```bash
python3 check.py   # prints PASS
```

## Example

Valid input:

```
id,qty
a,2
b,0
```

`validate("id,qty\na,2\nb,0")` -> `True`

Invalid inputs:

| Input | Reason |
|---|---|
| `"id,qty\na,-1"` | negative quantity |
| `"id,qty\na,1\na,1"` | duplicate id |
| `"id,qty\n"` | no data rows |
| `"id,qty\na,1,extra"` | field count mismatch |
| `"id,qty\n\"a,b\",2\n\"a,b\",3"` | duplicate quoted id |
| `"name,qty\nwidget,3"` | missing `id` column |