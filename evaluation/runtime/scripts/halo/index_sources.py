"""Build a local SQLite index from explicitly supplied public source artifacts."""

import argparse
import csv
import json
import sqlite3
from contextlib import closing
from pathlib import Path


def tanzil_verses(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        chapter, separator, remainder = line.partition("|")
        if separator and chapter.isdecimal():
            verse, text = remainder.split("|", 1)
            yield f"{chapter}:{verse}", text


def qul_rows(previews, aliases):
    for preview in previews:
        response = json.loads(preview.read_text(encoding="utf-8"))["props"]["preview"]
        for entry in response["entries"]:
            [verse] = entry["ayahs"]
            key = entry["key"]
            if entry["truncated"] or key != verse["key"] or not entry["text"]:
                raise ValueError(f"Invalid single-ayah preview for {key}")
            yield ("quran", key, verse["text"], entry["text"],
                   "QUL Uthmani preview / Pickthall v1703837716", aliases[key])


def lk_rows(path, book):
    with path.open(encoding="utf-8-sig", newline="") as source:
        for entry in csv.DictReader(source):
            if entry["Arabic_Matn"] and entry["English_Matn"]:
                number = entry["Hadith_number"].removesuffix(".0")
                yield ("hadith", f"LK:{book}:{number}", entry["Arabic_Matn"],
                       entry["English_Matn"], "LK publisher CSV, Matn columns", None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quran-match", type=Path, required=True)
    parser.add_argument("--qul-preview", type=Path, nargs="+", required=True)
    parser.add_argument("--lk-chapter", type=Path, nargs="+", default=[])
    parser.add_argument("--lk-book", default="Bukhari")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    rows = list(qul_rows(args.qul_preview, dict(tanzil_verses(args.quran_match))))
    for chapter in args.lk_chapter:
        rows.extend(lk_rows(chapter, args.lk_book))
    with closing(sqlite3.connect(args.output)) as database, database:
        database.execute(
            "CREATE TABLE scripture (kind TEXT, source_id TEXT, arabic TEXT, english TEXT,"
            " edition TEXT, match_arabic TEXT, PRIMARY KEY (kind, source_id))"
        )
        database.executemany("INSERT INTO scripture VALUES (?, ?, ?, ?, ?, ?)", rows)


if __name__ == "__main__":
    main()
