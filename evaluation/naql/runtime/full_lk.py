"""Load the complete pinned set of bilingual LK publisher Matn rows."""

from collections import Counter
from pathlib import Path

from passage_run import LK_EDITION, lk_publisher_rows

LK_REVISION = "c45fa64aa40bf1d4a34b9b35359640a583b02881"
LK_COUNTS = {
    "AbuDaud": 5_035,
    "Bukhari": 7_345,
    "IbnMaja": 4_402,
    "Muslim": 7_314,
    "Nesai": 5_601,
    "Tirmizi": 4_209,
}


def load_lk(checkout):
    """Return bilingual payloads in publisher filename and data-row order."""
    rows = list(lk_publisher_rows(Path(checkout), LK_REVISION))
    counts = Counter()
    for _, citation, arabic, english, _, _, publisher_row in rows:
        if not arabic.strip() or not english.strip():
            raise ValueError(f"Blank bilingual LK Matn at {publisher_row}")
        counts[citation.split("/", 1)[0]] += 1
    if counts != LK_COUNTS:
        raise ValueError(
            f"Unexpected bilingual LK Matn counts: {dict(counts)}. Expected {LK_COUNTS}."
        )
    return rows
