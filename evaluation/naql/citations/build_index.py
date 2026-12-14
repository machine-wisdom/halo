"""Build and open the pinned, full bilingual QUL and LK source index."""

import argparse
import hashlib
import io
import json
import os
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile, is_zipfile

import csv
import subprocess

QUL_CANDIDATE_SHA256 = (
    "f65fdcc26de33b8147383c9d4e48374dc66a792506fb9a300e3457039cd2d032"
)

def tanzil_verses(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        chapter, separator, remainder = line.partition("|")
        if separator and chapter.isdecimal():
            verse, text = remainder.split("|", 1)
            yield f"{chapter}:{verse}", text


LK_EDITION = "LK Hadith Corpus"

def lookup_spelling(text):
    return text.translate(str.maketrans({"ؤ": "ء", "ئ": "ء"}))


def lk_publisher_rows(hadith, revision):
    """Yield raw bilingual Matn and physical row IDs from the pinned checkout."""
    if not (hadith / ".git").exists():
        raise ValueError(
            f"{hadith} is not an LK Hadith Corpus checkout. "
            f"Clone https://github.com/ShathaTm/LK-Hadith-Corpus and check out {revision}."
        )
    git = ["git", "-C", str(hadith)]
    head = subprocess.run(
        [*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    if head.returncode or head.stdout.strip() != revision:
        raise ValueError(f"Check out pinned LK revision {revision} in {hadith}.")
    if subprocess.run(
        [*git, "diff", "--quiet", "HEAD", "--", "*.csv"], check=False
    ).returncode:
        raise ValueError(
            f"Restore tracked LK CSV files to revision {revision} in {hadith}."
        )
    paths = subprocess.run(
        [*git, "ls-files", "-z", "--", "*.csv"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\0")
    for name in sorted(filter(None, paths)):
        csv_path = hadith / name
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            for ordinal, row in enumerate(csv.DictReader(stream), start=1):
                number = row.get("Hadith_number")
                arabic = row.get("Arabic_Matn")
                english = row.get("English_Matn")
                if all((number, arabic, english)):
                    yield (
                        "hadith",
                        f"{csv_path.parent.name}/{csv_path.stem}/{number}",
                        arabic,
                        english,
                        LK_EDITION,
                        lookup_spelling(arabic),
                        f"{name}:{ordinal}",
                    )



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

UTHMANI_MD5 = "f82a2de14749180614eafc6ee2867403"
UTHMANI_SHA256 = "2d0b0e29cf7218695de1f96472c896ac90258f80cfeb3c9fa3f6e600ef3f7cd5"
QURAN_KEYS_SHA256 = "630908acd27cffa8a4004605155fe1887c1ff161936a6cd24e390d1aef3df2d5"
SCHEMA_VERSION = 1
INDEX_NAME = "sources.sqlite"
MANIFEST_NAME = "manifest.json"
SOURCE_COLUMNS = "kind, source_id, arabic, english, edition, match_arabic, publisher_row"


@dataclass(frozen=True)
class EnglishEdition:
    name: str
    translator: str
    version: str
    download_id: int
    md5: str
    sha256: str

    @property
    def quran_edition(self):
        return f"QUL Uthmani JSON 147 / {self.name} v{self.version} JSON {self.download_id}"


ENGLISH_EDITIONS = {
    "bridges": EnglishEdition(
        "Bridges", "Fadel Soliman", "1729166969", 411,
        "c5ca39aae0e8cce45e82e6822e302f55",
        "1e211cacdf2591a8dd34f48a77b65ea72a9230ea89100c992230c1eaf3319bdf",
    ),
    "pickthall": EnglishEdition(
        "Pickthall", "Marmaduke Pickthall", "1703837716", 271,
        "2033d7a8d067791bb16079c487a39756",
        "7aeaec1e6a0bed4ea5f5eaffe4363ecf721e3bf5dfb4b0098ddc13580fcea3d7",
    ),
}
DEFAULT_ENGLISH = "bridges"


def index_quran_edition(editions):
    known = {edition.quran_edition for edition in ENGLISH_EDITIONS.values()}
    if len(editions) != 1 or not editions <= known:
        raise ValueError("full source index requires one configured edition across all ayahs")
    return next(iter(editions))


def publisher_md5(data):
    # This public checksum identifies the producer's bytes, not a trust mechanism.
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


def _unique_object(fields):
    result = {}
    for key, value in fields:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_export(path, expected_md5, expected_sha256=None):
    data = Path(path).read_bytes()
    if publisher_md5(data) != expected_md5:
        raise ValueError(f"{Path(path).name} does not match the pinned publisher MD5")
    archive_sha256 = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and archive_sha256 != expected_sha256:
        raise ValueError(f"{Path(path).name} does not match the pinned publisher SHA-256")
    payload = data
    if is_zipfile(io.BytesIO(data)):
        with ZipFile(io.BytesIO(data)) as archive:
            entries = [entry for entry in archive.infolist()
                       if not entry.is_dir() and entry.filename.endswith(".json")]
            if len(entries) != 1:
                raise ValueError("expected one JSON file in the QUL export archive")
            payload = archive.read(entries[0])
    return json.loads(payload, object_pairs_hook=_unique_object), {
        "download_sha256": archive_sha256,
        "json_sha256": hashlib.sha256(payload).hexdigest(),
        "publisher_md5": expected_md5,
    }


def _text(value, key, edition):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{edition} has empty or invalid text at {key}")
    return value


def read_uthmani(raw):
    if not isinstance(raw, dict):
        raise ValueError("Uthmani export must be keyed by verse_key")
    result = {}
    for key, row in raw.items():
        if not isinstance(row, dict) or row.get("verse_key") != key:
            raise ValueError(f"Uthmani verse_key does not match outer key {key!r}")
        surah, ayah = _verse_order(key)
        if (row.get("surah", surah), row.get("ayah", ayah)) != (surah, ayah):
            raise ValueError(f"Uthmani coordinates do not match verse_key {key!r}")
        result[key] = _text(row.get("text"), key, "Uthmani")
    return result


def _verse_order(key):
    return tuple(map(int, key.split(":")))


def read_translation(raw, expected_keys):
    if isinstance(raw, dict):
        return {
            key: _text(row.get("t") if isinstance(row, dict) else row, key, "English translation")
            for key, row in raw.items()
        }
    if not isinstance(raw, list):
        raise ValueError("English translation export must be keyed by ayah or nested by chapter")
    chapter_sizes = Counter(_verse_order(key)[0] for key in expected_keys)
    if len(raw) != len(chapter_sizes):
        raise ValueError("English translation export has incorrect chapter coverage")
    result = {}
    for chapter, verses in enumerate(raw, 1):
        if not isinstance(verses, list) or len(verses) != chapter_sizes[chapter]:
            raise ValueError(f"English translation chapter {chapter} has incorrect verse coverage")
        for verse, text in enumerate(verses, 1):
            key = f"{chapter}:{verse}"
            result[key] = _text(text, key, "English translation")
    return result


def _check_keys(label, candidate, expected):
    missing, extra = set(expected) - set(candidate), set(candidate) - set(expected)
    if missing or extra:
        raise ValueError(f"{label} key mismatch: {len(missing)} missing, {len(extra)} extra")


def _quran_key_digest(keys):
    ordered = sorted(keys, key=_verse_order)
    return hashlib.sha256("\n".join(ordered).encode()).hexdigest()


def write_bundle(output, hafs, uthmani, english, lk_rows, sources, *, edition):

    _check_keys("Uthmani", uthmani, hafs)
    _check_keys("English translation", english, hafs)
    quran_edition = index_quran_edition({edition.quran_edition})
    if _quran_key_digest(hafs) != QURAN_KEYS_SHA256:
        raise ValueError("Simple Hafs canonical key coverage does not match QUL 1200")

    rows = [
        ("quran", key, uthmani[key], english[key], quran_edition, hafs[key], None)
        for key in sorted(hafs, key=_verse_order)
    ]
    rows.extend(lk_rows)
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"output bundle already exists: {output}")
    with tempfile.TemporaryDirectory(prefix=".source-index-", dir=output.parent) as staging:
        bundle = Path(staging) / "bundle"
        bundle.mkdir(mode=0o700)
        path = bundle / INDEX_NAME
        with closing(sqlite3.connect(path)) as database:
            with database:
                database.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                database.execute(
                    "CREATE TABLE scripture (kind TEXT NOT NULL, source_id TEXT NOT NULL,"
                    " arabic TEXT NOT NULL, english TEXT NOT NULL, edition TEXT NOT NULL,"
                    " match_arabic TEXT, publisher_row TEXT UNIQUE)"
                )
                database.execute(
                    "CREATE INDEX scripture_identity ON scripture(kind, source_id)"
                )
                database.executemany("INSERT INTO scripture VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
            stored = database.execute(f"SELECT {SOURCE_COLUMNS} FROM scripture ORDER BY rowid")
            if list(stored) != rows:
                raise ValueError("SQLite payload differs from the pinned publisher inputs")
        digest = _file_sha256(path)
        _read_full_rows(path, digest)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "index_filename": INDEX_NAME,
            "index_sha256": digest,
            "counts": {"quran": len(hafs), "surahs": 114,
                       "lk_matn": sum(LK_COUNTS.values()), "lk_by_book": LK_COUNTS},
            "sources": sources,
        }
        (bundle / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
        os.rename(bundle, output)
    return manifest


def _file_sha256(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _read_full_rows(path, expected_sha256):

    path = Path(path)
    if not path.is_file():
        raise ValueError("full source index unavailable")
    if _file_sha256(path) != expected_sha256:
        raise ValueError("full source index SHA-256 mismatch")

    uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as database:
            database.row_factory = sqlite3.Row
            records = [dict(row) for row in database.execute(
                f"SELECT {SOURCE_COLUMNS} FROM scripture ORDER BY rowid"
            )]
            version = database.execute("PRAGMA user_version").fetchone()[0]
    except sqlite3.Error as error:
        raise ValueError("invalid full source index schema") from error

    counts = Counter()
    quran_keys = []
    quran_editions = set()
    lk_rows = set()
    for row in records:
        kind, key = row["kind"], row["source_id"]
        _text(row["arabic"], key, "Arabic")
        _text(row["english"], key, "English")
        if kind == "quran":
            quran_keys.append(key)
            quran_editions.add(row["edition"])
            _text(row["match_arabic"], key, "Simple Hafs")
        elif kind == "hadith" and row["edition"] == LK_EDITION:
            publisher_row = _text(row["publisher_row"], key, "LK publisher row")
            counts[key.split("/", 1)[0]] += 1
            lk_rows.add(publisher_row)
        else:
            raise ValueError(f"unexpected source edition or kind for {key}")
    if (
        version != SCHEMA_VERSION
        or len(quran_keys) != 6236
        or _quran_key_digest(quran_keys) != QURAN_KEYS_SHA256
        or counts != LK_COUNTS
        or len(lk_rows) != sum(LK_COUNTS.values())
    ):
        raise ValueError("full source index schema or corpus coverage mismatch")
    index_quran_edition(quran_editions)
    return records


def main():

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uthmani", required=True, type=Path)
    parser.add_argument("--translation", required=True, type=Path, help="original QUL English JSON ZIP")
    parser.add_argument("--translation-edition", choices=["bridges"], default=DEFAULT_ENGLISH)
    parser.add_argument("--hafs", required=True, type=Path)
    parser.add_argument("--lk", required=True, type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    edition = ENGLISH_EDITIONS[args.translation_edition]
    try:
        if _file_sha256(args.hafs) != QUL_CANDIDATE_SHA256:
            raise ValueError("Simple Hafs SHA-256 mismatch")
        hafs = dict(tanzil_verses(args.hafs))
        arabic, arabic_pin = read_export(args.uthmani, UTHMANI_MD5, UTHMANI_SHA256)
        english, english_pin = read_export(args.translation, edition.md5, edition.sha256)
        manifest = write_bundle(
            args.output, hafs, read_uthmani(arabic), read_translation(english, hafs),
            load_lk(args.lk),
            {
                "uthmani": {**arabic_pin, "publisher": "Tarteel QUL", "download_id": 147,
                            "licence": "unconfirmed"},
                "english_translation": {
                    **english_pin, "publisher": "Tarteel QUL", "title": edition.name,
                    "translator": edition.translator, "version": edition.version,
                    "download_id": edition.download_id, "licence": "unconfirmed",
                },
                "simple_hafs": {"publisher": "Tarteel QUL", "resource_id": 1200,
                                "sha256": QUL_CANDIDATE_SHA256},
                "lk_matn": {"edition": LK_EDITION, "revision": LK_REVISION,
                            "attribution": "Altammami, Atwell and Alsalka (2019)"},
            },
            edition=edition,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    if manifest["index_sha256"] != "5ccd2e8721d849356fd5aecc04f29040368a7487868c727ecdd6da7e3a110ea7":
        parser.exit(1, f"Generated index differs from Naql checkpoint 30. Check the edition and SQLite version (expected 3.54.1, found {sqlite3.sqlite_version}). See output manifest.\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
