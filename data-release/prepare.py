"""Stage and verify the frozen Naql-9B data with Python 3.11+."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
from shutil import copyfile
from tempfile import TemporaryDirectory
import unicodedata


ROOT = Path(__file__).resolve().parent
BALANCED = Path("training/balanced-pool")
FROZEN = Path("training/frozen")
EVAL = Path("evaluation")
CONSUMED_ATTEMPTS = 30
PHRASE_WORDS = 12


def digest(path):
    with path.open("rb") as data:
        return file_digest(data, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def rows_with_hashes(path, id_key):
    rows = {}
    hashes = {}
    with path.open("rb") as source:
        for line in source:
            row = json.loads(line)
            row_id = row[id_key]
            if row_id in rows:
                raise ValueError(f"Duplicate {id_key} in {path.name}")
            rows[row_id] = row
            hashes[row_id] = sha256(line).hexdigest()
    return rows, hashes


def check_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def pins():
    return {
        Path(name).relative_to("private"): expected
        for expected, name in (line.split("  ", 1)
                               for line in (ROOT / "SHA256SUMS").read_text().splitlines())
    }


def verify_manifest(root, filename, expected_names):
    members = read_json(root / filename)["files"]
    if set(members) != expected_names:
        raise ValueError(f"Unexpected members in {root / filename}")
    for name, expected in members.items():
        check_hash(root / name, expected)


def normalized(words):
    tokens = ("".join(ch for ch in unicodedata.normalize("NFKC", word).lower()
                      if ch.isalnum()) for word in words)
    return tuple(token for token in tokens if token)


def grams(words):
    return {words[i:i + PHRASE_WORDS] for i in range(len(words) - PHRASE_WORDS + 1)}


def build_overlap(train, used, timed, index):
    exact = defaultdict(set)
    phrases = defaultdict(set)
    for episode, row in timed.items():
        words = tuple(word for block in row["blocks"] for word in block["words"])
        if words:
            exact[words].add(episode)
        for phrase in grams(normalized(words)):
            phrases[phrase].add(episode)

    raw_matches = {}
    phrase_matches = {}
    for row_id, row in train.items():
        words = tuple(row["word_updates"][-1]["words"])
        if words in exact:
            raw_matches[row_id] = {
                "eval_ids": sorted(exact[words]), "words": len(words),
            }
        matches = {episode for phrase in grams(normalized(words))
                   for episode in phrases.get(phrase, ())}
        if matches:
            phrase_matches[row_id] = sorted(matches)

    eval_family = {(row["source"], row["family_id"]) for row in index.values()}
    eval_audio = {row["source_audio_sha256"] for row in timed.values()}

    def report(ids):
        exact = {row_id: raw_matches[row_id] for row_id in sorted(ids & raw_matches.keys())}
        phrase = {row_id: phrase_matches[row_id] for row_id in sorted(ids & phrase_matches.keys())}
        families = {(train[row_id]["source"], train[row_id]["provenance"]["family_id"])
                    for row_id in ids}
        audio = {train[row_id]["provenance"]["source_audio_sha256"] for row_id in ids}
        exact_eval_ids = {episode for row in exact.values() for episode in row["eval_ids"]}
        phrase_eval_ids = {episode for episodes in phrase.values() for episode in episodes}
        return {
            "windows": len(ids),
            "by_source": Counter(train[row_id]["source"] for row_id in ids),
            "common_source_family_count": len(families & eval_family),
            "common_source_audio_sha256_count": len(audio & eval_audio),
            "exact_matches": exact,
            "exact_eval_ids": sorted(exact_eval_ids),
            "shared_phrase_matches": phrase,
            "shared_phrase_eval_ids": sorted(phrase_eval_ids),
            "flagged_eval_ids": sorted(exact_eval_ids | phrase_eval_ids),
        }

    return {
        "schema": "naql-9b-input-overlap-v1",
        "evaluation_windows": len(timed),
        "partial_match_words": PHRASE_WORDS,
        "consumed": report(used),
        "full_pool": report(train.keys()),
    }


def verify_data(root):
    for member, expected in pins().items():
        check_hash(root / member, expected)
    pool = root / BALANCED
    freeze = root / FROZEN
    verify_manifest(pool, "manifest.json", {"audit.json", "blocked.json", "sampler.jsonl", "training.jsonl"})
    verify_manifest(freeze / "pool", "receipt.json",
                    {"controls.jsonl", "reservations.json", "training.jsonl", "validation.jsonl"})
    experiment = read_json(freeze / "experiment.json")
    for name, pin in (("pool/receipt.json", "pool_sha256"),
                      ("source/manifest.json", "source_manifest_sha256"),
                      ("source/sources.sqlite", "source_index_sha256")):
        check_hash(freeze / name, experiment[pin])
    check_hash(freeze / "source/sources.sqlite", read_json(freeze / "source/manifest.json")["index_sha256"])

    train, _ = rows_with_hashes(pool / "training.jsonl", "id")
    sampler, _ = rows_with_hashes(pool / "sampler.jsonl", "id")
    timed, line_hashes = rows_with_hashes(root / EVAL / "timed-inputs.jsonl", "episode_id")
    index, _ = rows_with_hashes(root / EVAL / "evaluator-index.jsonl", "episode_id")
    schedule = read_json(pool / "schedule.json")
    attempts = schedule["attempts"]
    scheduled_ids = [row_id for attempt in attempts for row_id in attempt["ids"]]
    if (len(train) != 6646 or train.keys() != sampler.keys() or len(timed) != 423
            or line_hashes != {episode: row["input_sha256"] for episode, row in index.items()}
            or schedule["pool_sha256"] != digest(pool / "manifest.json")
            or schedule["seed"] != 20261208 or schedule["draws"] != 4
            or len(attempts) != 60 or len(set(scheduled_ids)) != len(scheduled_ids)
            or not set(scheduled_ids) <= train.keys()):
        raise ValueError("Frozen pool, schedule or panel linkage differs")
    for number, attempt in enumerate(attempts, 1):
        sources = Counter(sampler[row_id]["stratum"] for row_id in attempt["ids"])
        if attempt["attempt"] != number or sources != {"commentary": 4, "source_check": 4}:
            raise ValueError("Frozen schedule positions or stratum allocation differ")
    used = {row_id for attempt in attempts[:CONSUMED_ATTEMPTS] for row_id in attempt["ids"]}
    return build_overlap(train, used, timed, index)


def stage(args):
    private = ROOT / "private"
    if private.exists():
        raise ValueError("Private export already exists. Run verify, or stage from a fresh copy of the metadata.")
    archive = args.submission / "private"
    source_files = {
        FROZEN / "experiment.json": archive / "bundle/assets/a02-experiment.json",
        FROZEN / "source/manifest.json": args.source_manifest,
        FROZEN / "source/sources.sqlite": archive / "score-inputs/sources.sqlite",
    }
    with TemporaryDirectory(prefix=".private-stage-", dir=ROOT) as scratch:
        candidate = Path(scratch) / "private"
        for member in pins():
            if member.is_relative_to(FROZEN / "pool"):
                origin = args.frozen_pool / member.name
            elif member.is_relative_to(EVAL):
                origin = archive / "score-inputs" / member.name
            else:
                origin = source_files.get(member, archive / member)
            target = candidate / member
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with target.open("xb"):
                target.chmod(0o600)
            copyfile(origin, target)

        report = verify_data(candidate)
        audit = candidate / "overlap.json"
        with audit.open("x", encoding="utf-8") as output:
            audit.chmod(0o600)
            json.dump(report, output, indent=2, sort_keys=True)
            output.write("\n")
        candidate.rename(private)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="verify the private copy and recalculate the overlap report")
    export = commands.add_parser("stage", help="copy the pinned private inputs from existing authorized storage")
    export.add_argument("--submission", type=Path, default=ROOT.parent)
    export.add_argument("--frozen-pool", type=Path, required=True)
    export.add_argument("--source-manifest", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "stage":
            stage(args)
        report = verify_data(ROOT / "private")
        if report != read_json(ROOT / "private/overlap.json"):
            raise ValueError("Stored overlap report differs from the recalculated result")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Verified {len(pins())} private files, {report['full_pool']['windows']} candidate windows, "
          f"{report['consumed']['windows']} consumed windows and {report['evaluation_windows']} evaluation windows.")
    for scope in ("consumed", "full_pool"):
        row = report[scope]
        print(f"{scope}: {len(row['exact_matches'])} exact matches and {len(row['shared_phrase_matches'])} "
              f"shared-phrase windows with {len(row['shared_phrase_eval_ids'])} evaluation inputs.")


if __name__ == "__main__":
    main()
