"""Extract QUL's Simple script verse keys from its public development dump."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

DUMP_SHA256 = "212077277691d3c053de80c9c8c85170b236b0dddf332c16ec634a19b75fabcb"
TABLE = "COPY quran.quran_script_by_verses ("
RESOURCE = "1200"  # Simple script, Hafs


def candidates(archive):
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != DUMP_SHA256:
        raise ValueError("Supply the pinned public QUL development dump")
    rows = {}
    with ZipFile(archive) as zipped, zipped.open("mini_quran_dev.sql") as source:
        for raw in source:
            if raw.startswith(TABLE.encode()):
                columns = raw.decode().removeprefix(TABLE).split(")", 1)[0].split(", ")
                key_index = columns.index("key")
                text_index = columns.index("text")
                resource_index = columns.index("resource_content_id")
                qirat_index = columns.index("qirat_id")
                break
        else:
            raise ValueError("QUL verse COPY block absent")
        for raw in source:
            line = raw.decode().rstrip("\n")
            if line == r"\.":
                break
            fields = line.split("\t")
            if fields[resource_index] != RESOURCE or fields[qirat_index] != "1":
                continue
            key, value = fields[key_index], fields[text_index]
            surah, separator, ayah = key.partition(":")
            if (
                not separator
                or not surah.isdecimal()
                or not ayah.isdecimal()
                or not value
                or "\\" in value
                or "|" in value
                or key in rows
            ):
                raise ValueError(f"Unsupported or duplicate QUL record for {key}")
            rows[key] = f"{surah}|{ayah}|{value}\n"
    if len(rows) != 6236 or len({key.split(":", 1)[0] for key in rows}) != 114:
        raise ValueError(
            f"Expected 6,236 QUL verses across 114 chapters, found {len(rows)}"
        )
    return (
        rows[key]
        for key in sorted(rows, key=lambda key: tuple(map(int, key.split(":"))))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = candidates(args.archive)
    with args.output.open("x", encoding="utf-8", newline="\n") as destination:
        destination.writelines(rows)


if __name__ == "__main__":
    main()
