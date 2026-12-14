"""Run the frozen passage probe against a user-controlled loopback model."""

import argparse
import csv
import hashlib
import json
import os
import sqlite3
import subprocess
import time
import urllib.request
from contextlib import closing
from pathlib import Path

from lookup import ScriptureIndex, bounds

LK_EDITION = "LK Hadith Corpus"


def quran_file(path):
    verses = {}
    for line in path.read_text().splitlines():
        parts = line.split("|", maxsplit=2)
        if len(parts) == 3 and all(item.isdigit() for item in parts[:2]):
            chapter, verse, text = parts
            verses[f"{chapter}:{verse}"] = text
    if len(verses) != 6236:
        raise ValueError(f"Expected 6236 Qur'an verses in {path}, got {len(verses)}")
    return verses


def lookup_spelling(text):
    return text.translate(str.maketrans({"ؤ": "ء", "ئ": "ء"}))


def source_index(database, simple, previews, hadith, protocol):
    """Build the probe SQLite index with the pinned QUL previews and bilingual LK."""
    simple = quran_file(simple)
    records = []
    for key, digest in protocol["lookup_sources"]["quran"]["preview_sha256"].items():
        preview = (previews / f"qul-{key.replace(':', '-')}-preview.json").read_bytes()
        if hashlib.sha256(preview).hexdigest() != digest:
            raise ValueError(f"QUL preview changed for {key}")
        (entry,) = json.loads(preview)["props"]["preview"]["entries"]
        (verse,) = entry["ayahs"]
        if entry["key"] != key or verse["key"] != key or entry["truncated"]:
            raise ValueError(
                f"QUL preview did not include the complete source record {key}"
            )
        records.append(
            (
                "quran",
                key,
                verse["text"],
                entry["text"],
                "QUL Uthmani / Pickthall v1703837716",
                lookup_spelling(simple[key]),
            )
        )
    revision = protocol["lookup_sources"]["hadith"]["git_revision"]
    hadith_records = list(lk_rows(hadith, revision))
    if len(hadith_records) != 33_906:
        raise ValueError(
            f"Expected 33,906 bilingual LK Matn records at {revision}, "
            f"found {len(hadith_records):,}. Restore the complete pinned publisher checkout."
        )
    with open(database, "x", opener=lambda path, flags: os.open(path, flags, 0o600)):
        pass
    try:
        with closing(sqlite3.connect(database)) as connection, connection:
            connection.execute(
                "CREATE TABLE scripture (kind TEXT, source_id TEXT, arabic TEXT, english TEXT,"
                " edition TEXT, match_arabic TEXT)"
            )
            connection.executemany(
                "INSERT INTO scripture VALUES (?, ?, ?, ?, ?, ?)", records
            )
            connection.executemany(
                "INSERT INTO scripture VALUES (?, ?, ?, ?, ?, ?)", hadith_records
            )
    except (OSError, sqlite3.Error, ValueError):
        database.unlink(missing_ok=True)
        raise


def lk_rows(hadith, revision):
    for kind, source_id, arabic, english, edition, match, _ in lk_publisher_rows(
        hadith, revision
    ):
        yield kind, source_id, arabic.strip(), english.strip(), edition, match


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


def offset_keys(inclusive):
    return ("first_word_id", "last_word_id") if inclusive else ("start", "end")


def offsets(span, inclusive):
    start, end = (span.get(key) for key in offset_keys(inclusive))
    if inclusive and type(end) is int:
        end += 1
    return start, end


def tools(inclusive=False):
    keys = offset_keys(inclusive)
    schema = {
        "type": "object",
        "properties": {key: {"type": "integer"} for key in keys},
        "required": list(keys),
        "additionalProperties": False,
    }
    return [
        {
            "type": "function",
            "function": {
                "name": f"lookup_{kind}",
                "description": f"Look up the exact indexed Arabic span for {label}. Returns a verified result or a status.",
                "parameters": schema,
            },
        }
        for kind, label in (
            ("quran", "a Qur'an quotation"),
            ("hadith", "a verbatim hadith quotation"),
        )
    ]


class RejectRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def request(port, request_data):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(request_data, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json"},
    )
    local_only = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), RejectRedirects()
    )
    with local_only.open(req, timeout=240) as response:
        return json.load(response)


def decode_spans(content):
    content = (content or "").strip()
    if content.startswith("```") and content.endswith("```"):
        content = content.split("\n", 1)[1][:-3]
    try:
        document = json.loads(content)
        spans = document["spans"]
    except (KeyError, TypeError, ValueError):
        return None
    return spans if isinstance(spans, list) else None


def render(content, trace, word_count, inclusive=False):
    spans = decode_spans(content)
    if spans is None:
        return {"complete": False, "captions": [], "malformed_output": True}
    results = {
        (call["kind"], call["start"], call["end"]): call["result"]
        for call in trace
        if bounds(call["start"], call["end"], word_count)
        and call["result"]["status"] != "already_called"
    }
    captions = []
    issues = []
    cursor = 0
    for span in spans:
        if not isinstance(span, dict):
            issues.append("malformed_span")
            continue
        start, end = offsets(span, inclusive)
        kind = span.get("kind")
        if not bounds(start, end, word_count):
            issues.append("invalid_bounds")
            continue
        if start != cursor:
            issues.append("coverage_gap_or_overlap")
        cursor = end
        caption = {"kind": kind, "start": start, "end": end}
        if kind in ("quran", "hadith"):
            if span.get("text"):
                issues.append("scripture_text_supplied_by_model")
            result = results.get((kind, start, end), {"status": "not_called"})
            caption["status"] = result["status"]
            if result["status"] == "verified":
                caption.update(
                    {
                        key: result[key]
                        for key in ("source_id", "english", "arabic", "edition")
                    }
                )
        elif kind in ("commentary", "hadith_by_meaning") and isinstance(
            span.get("text"), str
        ):
            caption["english"] = span["text"]
        else:
            issues.append("invalid_caption")
            continue
        captions.append(caption)
    return {
        "complete": not issues and cursor == word_count,
        "captions": captions,
        "issues": issues,
    }


def run(args):
    protocol = json.loads(args.protocol.read_text())
    system = args.prompt.read_text()
    transcript_bytes = args.transcript.read_bytes()
    if (
        hashlib.sha256(transcript_bytes).hexdigest()
        != protocol["frozen_transcript_sha256"]
    ):
        raise ValueError("Transcript does not match the frozen probe protocol")
    arabic = transcript_bytes.decode()
    words = arabic.split()
    transcript = "\n".join(f"{i} {word}" for i, word in enumerate(words))
    index = ScriptureIndex.from_sqlite(args.database)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": transcript},
    ]
    trace = []
    turns = []
    begin = time.perf_counter()
    final = None
    call_counts = {}
    stop_after_duplicate = False
    for _ in range(6):
        turn_start = time.perf_counter()
        result = request(
            args.port,
            {
                "model": args.model,
                "messages": messages,
                "tools": tools(args.inclusive),
                "tool_choice": "auto",
                "temperature": 0.0,
                "seed": 20261208,
                "max_tokens": 1100,
            },
        )
        turns.append(
            {"elapsed_seconds": time.perf_counter() - turn_start, "response": result}
        )
        assistant = result["choices"][0]["message"]
        calls = assistant.get("tool_calls") or []
        if not calls:
            final = assistant.get("content")
            break
        messages.append(assistant)
        for call in calls:
            function = call["function"]
            kind = function["name"].removeprefix("lookup_")
            try:
                arguments = json.loads(function["arguments"])
                start, end = offsets(arguments, args.inclusive)
            except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
                start, end = None, None
            tool_start = time.perf_counter()
            key = (
                (kind, start, end)
                if bounds(start, end, len(words))
                else (kind, None, None)
            )
            count = call_counts.get(key, 0)
            call_counts[key] = count + 1
            if args.inclusive and count:
                resolved = {"status": "already_called"}
                stop_after_duplicate |= count >= 2
            else:
                resolved = index.lookup(
                    lookup_spelling(arabic), function["name"], start, end
                )
            trace.append(
                {
                    "kind": kind,
                    "start": start,
                    "end": end,
                    "result": resolved,
                    "elapsed_seconds": time.perf_counter() - tool_start,
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": function["name"],
                    "content": json.dumps(resolved, ensure_ascii=False),
                }
            )
        if stop_after_duplicate:
            break
    return {
        "model": args.model,
        "transcript_sha256": protocol["frozen_transcript_sha256"],
        "prompt_sha256": hashlib.sha256(system.encode()).hexdigest(),
        "elapsed_seconds": time.perf_counter() - begin,
        "provider_charge_usd": 0,
        "tools": trace,
        "turns": turns,
        "render": render(final, trace, len(words), args.inclusive),
    }


def main():
    defaults = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    prepare = sub.add_parser("index")
    for argument in ("database", "simple", "previews", "hadith"):
        prepare.add_argument(argument, type=Path)
    prepare.add_argument(
        "--protocol", type=Path, default=defaults / "passage-probe.json"
    )
    probe = sub.add_parser("run")
    for argument in ("database", "transcript", "output"):
        probe.add_argument(argument, type=Path)
    probe.add_argument("--inclusive", action="store_true")
    probe.add_argument("--model", required=True)
    probe.add_argument("--port", type=int, required=True)
    probe.add_argument("--prompt", type=Path, default=defaults / "passage-v1.txt")
    probe.add_argument("--protocol", type=Path, default=defaults / "passage-probe.json")
    args = parser.parse_args()
    if args.action == "index":
        source_index(
            args.database,
            args.simple,
            args.previews,
            args.hadith,
            json.loads(args.protocol.read_text()),
        )
        return
    if args.output.resolve().is_relative_to(defaults.parents[1]):
        parser.error("write the passage trace outside the repository")
    result = run(args)
    with open(
        args.output, "x", opener=lambda path, flags: os.open(path, flags, 0o600)
    ) as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
