"""Rehearse a frozen training caption episode through the offline v3 environment.

Native Halo provider rollouts are separate from this scripted rehearsal.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from full_source_index import INDEX_NAME, MANIFEST_NAME, SCHEMA_VERSION, open_full_index
from lookup import bounds
from offline_caption import CaptionSession
from reward_v3 import PAYLOAD, SCRIPTURE
from serving.source_render import validate_source
from training.reference_writer import _write_private
from training.score_rollout_v3 import grade_rollout


PACKET_SPLITS = {"train.jsonl": "training", "validation.jsonl": "validation"}
SOURCE_FIELDS = (*PAYLOAD, "start", "end", "source_index_sha256")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def load_packet(path):
    """Accept a final training packet only when it matches its writer receipt."""
    split = PACKET_SPLITS.get(path.name)
    if split is None:
        raise ValueError("Expected a final writer train or validation packet")
    raw = path.read_bytes()
    receipt_raw = path.with_name("receipt.json").read_bytes()
    receipt = json.loads(receipt_raw)["packets"][split]
    actual = digest(raw)
    if actual != receipt.get("sha256"):
        raise ValueError("Writer packet digest differs from its receipt")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(rows) != receipt.get("episodes") or any(
        row.get("split") != split or row.get("source") not in ("DAR", "SAT") for row in rows
    ):
        raise ValueError("Writer packet count, source or split does not match its receipt")
    return rows, {"packet_sha256": actual, "writer_receipt_sha256": digest(receipt_raw)}


def positive_quote(row):
    return (
        row.get("kind") in SCRIPTURE
        and row.get("known", True)
        and row.get("mode", "verified") == "verified"
    )


def run_episode(episode, index, translator, score_pairs, *, suspected=()):
    """Run the normal policy boundary and score the emitted records with hidden references."""
    if not isinstance(index.digest, str) or not index.digest or episode.get("source_index_sha256") != index.digest:
        raise ValueError("Episode index digest differs from the loaded source index")
    if any(
        quote.get("source_index_sha256") != index.digest
        for quote in episode.get("quotes", ()) if positive_quote(quote)
    ):
        raise ValueError("Verified target index digest differs from the loaded source index")
    arabic = episode.get("arabic")
    if not isinstance(arabic, str) or not arabic.strip():
        raise ValueError("Expected a nonempty indexed Arabic episode")

    # The policy sees indexed words and ordinary tool responses. Frozen
    # quotation targets and commentary references stay on the reward side.
    capture = CaptionSession(index).process(arabic.split(), translator, suspected=suspected)
    return {"capture": capture, "reward": grade_rollout(episode, capture, score_pairs)}


class FixtureUnavailable(ValueError):
    """An episode lacks the fully known structure needed by this positive rehearsal."""


def final_span(kind, start, end, text=None):
    span = {"kind": kind, "first_word_id": start, "last_word_id": end - 1}
    if text is not None:
        span["text"] = text
    return span


class ScriptedFixture:
    """Inject one ordered lookup turn and one caption final with frozen wording."""

    def __init__(self, episode):
        quotes = episode.get("quotes", ())
        if not quotes or not all(map(positive_quote, quotes)):
            raise FixtureUnavailable("Rehearsal requires fully verified scripture targets")

        words = episode["arabic"].split()
        regions = episode.get("commentary_spans", ())
        meanings = [row for row in episode.get("commentary", ()) if row.get("known", True)]
        if not regions or not meanings:
            raise FixtureUnavailable("Rehearsal requires frozen commentary on the speech regions")
        ordered = sorted(
            [(row, row["kind"]) for row in quotes] + [(row, "commentary") for row in regions],
            key=lambda item: (item[0]["start"], item[0]["end"]),
        )
        spans, calls = [], []
        covered = 0
        for row, kind in ordered:
            start, end = row["start"], row["end"]
            if not bounds(start, end, len(words)) or start != covered:
                raise FixtureUnavailable("Rehearsal spans must form a disjoint complete word partition")
            covered = end
            if kind in SCRIPTURE:
                span = final_span(kind, start, end)
                calls.append({
                    "id": f"fixture-lookup-{len(calls) + 1}",
                    "type": "function",
                    "function": {
                        "name": f"lookup_{kind}",
                        "arguments": json.dumps({
                            "first_word_id": start,
                            "last_word_id": end - 1,
                        }),
                    },
                })
            else:
                references = [
                    meaning["reference"].strip()
                    for meaning in sorted(meanings, key=lambda item: (item["start"], item["end"]))
                    if start <= meaning["start"] < meaning["end"] <= end
                ]
                if not references or not all(references):
                    raise FixtureUnavailable("Rehearsal speech region has no frozen English meaning")
                span = final_span(kind, start, end, " ".join(references))
            spans.append(span)
        if covered != len(words):
            raise FixtureUnavailable("Rehearsal spans do not cover the entire word sequence")
        self.calls = calls
        self.final = json.dumps({"spans": spans}, ensure_ascii=False)

    def __call__(self, messages):
        if messages[-1]["role"] == "user":
            return {"content": None, "tool_calls": self.calls}
        return {"content": self.final}


def check_rehearsal(episode, index, result):
    """Require exact canonical source payloads bound to accepted real-lookup receipts."""
    capture = result["capture"]
    if not capture["attempts"] or capture["attempts"][-1]["status"] != "complete":
        raise ValueError("The ordinary binder did not complete the scripted episode")
    verified = [row for row in capture["records"] if row["status"] == "verified"]
    expected = [row for row in episode["quotes"] if positive_quote(row)]
    if not expected or len(verified) != len(expected):
        raise ValueError("Positive target count differs from verified emitted captions")
    count = dict.fromkeys(SCRIPTURE, 0)
    accepted = validate_source(capture["receipts"], len(episode["arabic"].split()))
    receipts = {row["call_id"]: row for row in accepted}
    expected_by_span = {(row["kind"], row["start"], row["end"]): row for row in expected}
    for record in verified:
        kind = record["kind"]
        wanted = expected_by_span.pop((kind, record["start"], record["end"]), None)
        receipt = receipts.get(record.get("origin_call_id"))
        canonical = index.payloads.get((kind, record.get("source_id")))
        if wanted is None or receipt is None or canonical is None:
            raise ValueError("Verified caption lacks its target, accepted receipt or canonical index row")
        if (
            any(record.get(field) != canonical[field] for field in PAYLOAD[:4])
            or any(record.get(field) != wanted.get(field) for field in SOURCE_FIELDS)
            or any(record.get(field) != receipt["result"].get(field) for field in SOURCE_FIELDS[:-1])
            or receipt["source_index_sha256"] != index.digest
        ):
            raise ValueError("Verified caption did not match the exact canonical index payload and receipt")
        count[kind] += 1
    if result["reward"]["reason"] != "ordinary":
        raise ValueError("The v3 scorer rejected the scripted rehearsal")
    return count


def choose_episode(loaded, episode_id):
    by_id = {}
    for rows, packet in loaded:
        for row in rows:
            identifier = row.get("id")
            if not isinstance(identifier, str) or not identifier or identifier in by_id:
                raise ValueError("Final packets must contain distinct episode IDs")
            by_id[identifier] = (row, packet)
    if episode_id is not None:
        if episode_id not in by_id:
            raise ValueError("Requested episode is absent from the approved packets")
        row, packet = by_id[episode_id]
        return row, packet, ScriptedFixture(row)
    candidates = sorted(by_id.values(), key=lambda item: (
        item[0]["split"] != "training", item[0]["source"] != "DAR", item[0]["id"],
    ))
    for row, packet in candidates:
        try:
            script = ScriptedFixture(row)
        except FixtureUnavailable:
            continue
        return row, packet, script
    raise FixtureUnavailable("Approved packets contain no eligible positive scripted fixture")


def main():
    from training.commentary_scorer import CommentaryScorer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, action="append", required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--scorer-dir", type=Path, required=True)
    parser.add_argument("--episode-id")
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    try:
        episode, packet, script = choose_episode(map(load_packet, args.packet), args.episode_id)
        manifest = json.loads((args.bundle / MANIFEST_NAME).read_bytes())
        if (
            manifest.get("schema_version") != SCHEMA_VERSION
            or manifest.get("index_filename") != INDEX_NAME
            or manifest.get("index_sha256") != episode.get("source_index_sha256")
        ):
            raise ValueError("Bundle manifest does not bind the approved episode index digest")
        index = open_full_index(args.bundle / INDEX_NAME, manifest["index_sha256"])
        scorer = CommentaryScorer(args.scorer_dir)
        outcome = run_episode(episode, index, script, scorer.score)
        verified = check_rehearsal(episode, index, outcome)
        reward = outcome["reward"]
        summary = {
            "scope": "scripted offline training episode rehearsal",
            "source": episode["source"],
            "split": episode["split"],
            "episode_id_sha256": digest(episode["id"].encode()),
            **packet,
            "source_index_sha256": index.digest,
            "verified_source_bindings": verified,
            "commentary_verdicts": dict(Counter(reward["commentary_grades"].values())),
            "emitted_records": len(outcome["capture"]["records"]),
            "attempts": len(outcome["capture"]["attempts"]),
            "raw": reward["raw"],
            "normalized": reward["normalized"],
        }
        if args.capture is not None:
            raw = (json.dumps({"episode_id": episode["id"], **outcome}, ensure_ascii=False,
                              indent=2, sort_keys=True) + "\n").encode()
            _write_private(args.capture, raw)
            summary["capture_sha256"] = digest(raw)
    except (ValueError, KeyError, TypeError, OSError, ImportError) as error:
        parser.exit(1, f"Offline training episode rehearsal failed ({type(error).__name__}).\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
