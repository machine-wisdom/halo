"""Local exact matching for pre-verified bilingual scripture units."""

import sqlite3
import unicodedata
from contextlib import closing
from pathlib import Path


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("ـ", "")
    text = "".join(
        char for char in text if not unicodedata.category(char).startswith("M")
    )
    text = text.translate(str.maketrans("أإآٱى", "ااااي"))
    return " ".join("".join(char if char.isalnum() else " " for char in text).split())


def bounds(start, end, length):
    return type(start) is int and type(end) is int and 0 <= start < end <= length


def valid_heard_alignment(row, kind):
    """Check validated extents against the counts on an error-tolerant edit alignment.

    A Qur'an alignment always releases the whole verse, so its receipt is verified. A Hadith alignment may
    cover part of a narration, and that receipt is a citation.
    """
    heard_size = row["end"] - row["start"]
    source_size = row["source_end"] - row["source_start"]
    proof = row.get("word_alignment")
    if proof is None:
        return heard_size == source_size
    statuses = {"quran": ("verified",), "hadith": ("verified", "cited")}.get(kind, ())
    if row["status"] not in statuses or not isinstance(proof, (tuple, list)) or len(proof) != 2:
        return False
    matched, edits = proof
    return (type(matched) is int and type(edits) is int and 0 < matched <= min(heard_size, source_size)
            and max(heard_size, source_size) <= matched + edits <= heard_size + source_size - matched)


class ScriptureIndex:
    """Index exact, contiguous bilingual units; hold ambiguous or partial matches."""

    def __init__(self, records):
        self.by_source = {}
        self.complete = {}
        self.partials = set()
        for record in records:
            if not all(
                record[field] for field in ("source_id", "arabic", "english", "edition")
            ):
                raise ValueError(
                    "A bilingual unit requires a source ID, Arabic, English and edition"
                )
            kind = record["kind"]
            self.by_source[kind, record["source_id"]] = record
            words = tuple(
                normalize(record.get("match_arabic") or record["arabic"]).split()
            )
            self.complete.setdefault((kind, words), []).append(record)
            if kind == "quran":
                for start in range(len(words)):
                    for end in range(start + 1, len(words) + 1):
                        if start or end != len(words):
                            self.partials.add((kind, words[start:end]))

    @classmethod
    def from_sqlite(cls, path):
        """Read the project-local bilingual index schema without mutating it."""
        uri = Path(path).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT kind, source_id, arabic, english, edition, match_arabic FROM scripture"
            )
            return cls(map(dict, rows))

    def lookup(self, arabic, name, start, end):
        words = arabic.split()
        if name not in {"lookup_quran", "lookup_hadith"} or not bounds(
            start, end, len(words)
        ):
            return {"status": "malformed"}
        key = (
            name.removeprefix("lookup_"),
            tuple(normalize(" ".join(words[start:end])).split()),
        )
        candidates = self.complete.get(key, [])
        if len(candidates) == 1 and key not in self.partials:
            return {**candidates[0], "status": "verified"}
        if candidates or key in self.partials:
            return {"status": "held"}
        return {"status": "unresolved"}
