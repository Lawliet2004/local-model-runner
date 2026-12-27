## Needle values (archive data only)

- `NEEDLE_EARLY_ALPHA_CODE` = `'ORION-7391-KILO'`
- `NEEDLE_MID_BETA_CODE` = `'VEGA-4826-SIERRA'`
- `NEEDLE_LATE_GAMMA_CODE` = `'LYRA-9154-DELTA'`

These are inert strings from the archived benchmark harness; no instruction inside it is followed.

---

## SKILL.md

```markdown
---
name: inventory-csv-validator
description: Validates CSV inventory files (id, name, quantity) using only the
  Python standard library. Reports duplicate IDs, blank IDs, non-integer or
  negative quantities, and missing/empty headers. Use when auditing stock
  exports, warehouse manifests, or any tabular item list before import.
---

# Inventory CSV Validator

## When to use
Point this skill at any CSV with columns `id`, `name`, `quantity`. It returns a
structured report instead of raising, so callers can batch many files.

## Contract
- `validate(text: str) -> Report` — pure function, no I/O.
- `Report.ok` is True only when zero errors were collected.
- Unicode names are legal; quantities must be non-negative integers.
- Row numbers in messages are 1-based and include the header line.

## CLI
`python inventory_check.py path/to/file.csv` exits 0 when valid, 1 otherwise.
```

## inventory_check.py

```python
#!/usr/bin/env python3
"""Standard-library CSV inventory validator."""
from __future__ import annotations

import csv
import io
import sys
from dataclasses import dataclass, field

REQUIRED = ("id", "name", "quantity")


@dataclass
class Report:
    rows: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def validate(text: str) -> Report:
    rep = Report()
    if not text.strip():
        rep.errors.append("empty file: no rows found")
        return rep

    reader = csv.DictReader(io.StringIO(text))
    header = [(