"""CSV inventory validator.

Rules:
- Must have a header row plus at least one data row.
- Every row must have the same number of fields as the header.
- The 'id' column (case-insensitive) must contain unique values.
- The 'qty' column (case-insensitive) must contain non-negative integers.
- Proper CSV quoting is supported (e.g. "a,b" is a single id field).
"""

import csv
import io


def validate(text):
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) < 2:
        return False  # header only, no data rows

    try:
        rows = list(csv.reader(io.StringIO(text)))
    except csv.Error:
        return False

    rows = [row for row in rows if row]  # skip blank lines
    if len(rows) < 2:
        return False

    header = [h.strip().lower() for h in rows[0]]
    if "id" not in header or "qty" not in header:
        return False

    id_idx = header.index("id")
    qty_idx = header.index("qty")

    seen_ids = set()
    for row in rows[1:]:
        if len(row) != len(header):
            return False

        item_id = row[id_idx].strip()
        if not item_id or item_id in seen_ids:
            return False  # empty or duplicate id
        seen_ids.add(item_id)

        qty_raw = row[qty_idx].strip()
        if not qty_raw.isdigit():
            return False  # qty must be a non-negative integer
    return True