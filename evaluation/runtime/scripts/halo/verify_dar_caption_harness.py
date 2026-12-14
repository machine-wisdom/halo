"""Run the scripted DAR caption-harness acceptance checks on the frozen excerpt."""

import argparse
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path

from full_source_index import open_full_index


REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_START_MS = 720_000
SOURCE_END_MS = 750_000
AUDIO_SHA256 = "77f2082f2eaf7b7fd101466d46d1d9dc05302515bcc1063cd7a72f03c1a95104"
TRACK_SHA256 = "1526841117e6f53f18a697a69f1bb2a37dbed11952a183f8130319c7928cf62b"
INDEX_SHA256 = "5ccd2e8721d849356fd5aecc04f29040368a7487868c727ecdd6da7e3a110ea7"
VERIFIED = (4, 16)
PARTIAL = (22, 31)
SUSPECTED = (("quran", *VERIFIED), ("quran", *PARTIAL))
OPEN_SUSPECTED = (SUSPECTED[0], ("quran", PARTIAL[0], None))
GENERATED = "SCRIPTED_CONTROL_UNSUPPORTED_WORDING"


class CheckFailure(Exception):
    """An acceptance failure with a summary safe to share."""


def check(condition, label):
    if not condition:
        raise CheckFailure(label)


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def timed_input(audio, track):
    # Reuse the original-caption word alignment from the replay comparator.
    replay_path = str(REPO_ROOT / "replay")
    sys.path.insert(0, replay_path)
    try:
        from youtube_compare import timed_words
    finally:
        sys.path.remove(replay_path)

    check(audio.stat().st_size == 30 * 16_000 * 4, "frozen PCM size")
    check(file_digest(audio) == AUDIO_SHA256, "frozen PCM digest")
    track_bytes = track.read_bytes()
    check(hashlib.sha256(track_bytes).hexdigest() == TRACK_SHA256, "frozen track digest")
    excerpt = [
        (time, word)
        for time, word in timed_words(json.loads(track_bytes))
        if SOURCE_START_MS <= time < SOURCE_END_MS
    ]
    check(len(excerpt) == 45, "frozen word count")
    check((excerpt[0][0], excerpt[-1][0]) == (720_898, 749_299), "frozen cue bounds")
    return [word for _, word in excerpt]


def lookup_call(call_id, bounds):
    start, end = bounds
    return {
        "type": "function",
        "id": call_id,
        "function": {
            "name": "lookup_quran",
            "arguments": json.dumps({"first_word_id": start, "last_word_id": end - 1}),
        },
    }


def call_response(*calls):
    return {"tool_calls": list(calls), "content": None}


def model_span(kind, start, end, **fields):
    return {
        "kind": kind,
        "first_word_id": start,
        "last_word_id": end - 1,
        **fields,
    }


def final_response(*spans):
    return {"content": json.dumps({"spans": spans})}


INTRO = model_span("commentary", 0, 4, text="Scripted introduction.")
BETWEEN = model_span("commentary", 16, 22, text="Scripted transition to the next quotation.")
RETURN = model_span("commentary", 31, 45, text="Scripted return to commentary.")
VERSE = model_span("quran", *VERIFIED)
HOLD = model_span("quran", *PARTIAL)
FULL_FINAL = final_response(INTRO, VERSE, BETWEEN, HOLD, RETURN)
LOOKUP_BOTH = call_response(lookup_call("verse", VERIFIED), lookup_call("partial", PARTIAL))


class Script:
    def __init__(self, *responses):
        self.pending = list(responses)

    def __call__(self, messages):
        check(bool(messages), "translator received no conversation")
        check(bool(self.pending), "unexpected translator request")
        return self.pending.pop(0)


def execute(session, words, trace, *responses, suspected=SUSPECTED, speech_boundary=True):
    script = Script(*responses)
    result = session.process(words, script, suspected, speech_boundary=speech_boundary)
    trace.append(result)
    check(not script.pending, "harness did not consume the scripted translator responses")
    return result


def order(result):
    return [(r["kind"], r["start"], r["end"]) for r in result["records"]]


def check_verified_and_held(index, result):
    records = result["records"]
    verified = [r for r in records if r.get("status") == "verified"]
    check(len(verified) == 1, "expected one verified caption")
    verse = verified[0]
    expected = index.payloads[("quran", "41:20")]
    for field in ("source_id", "edition", "arabic", "english"):
        check(verse.get(field) == expected[field], f"verified payload differs in {field}")
    check((verse["start"], verse["end"]) == VERIFIED, "verified heard word bounds")
    check((verse.get("source_start"), verse.get("source_end")) == (0, 12), "verified source extent")
    check(verse.get("source_index_sha256") == INDEX_SHA256, "verified index provenance")
    receipt = next(
        (r for r in result["receipts"] if r["call_id"] == verse.get("origin_call_id")),
        None,
    )
    check(receipt is not None, "verified emission lacks a traceable tool receipt")
    check(receipt["result"].get("status") == "verified", "receipt was not accepted")
    check(receipt["result"].get("source_id") == "41:20", "receipt identifies the wrong source")

    held = [r for r in records if r.get("status") == "held"]
    check(len(held) == 1, "expected one explicit partial hold")
    check((held[0]["start"], held[0]["end"]) == PARTIAL, "partial held word bounds")
    check(not any(held[0].get(k) for k in ("source_id", "arabic", "english")), "held payload leaked")


def check_valid(index, result):
    check(
        order(result) == [
            ("commentary", 0, 4),
            ("quran", 4, 16),
            ("commentary", 16, 22),
            ("quran", 22, 31),
            ("commentary", 31, 45),
        ],
        "ordered introduction, quotations, and commentary",
    )
    check_verified_and_held(index, result)
    for record, scripted in zip(result["records"][::2], (INTRO, BETWEEN, RETURN), strict=True):
        check(record.get("english") == scripted["text"], "scripted commentary missing or changed")


def check_gap(result, start, end):
    check(
        any(
            r["kind"] == r.get("status") == "gap"
            and (r["start"], r["end"]) == (start, end)
            and not any(r.get(key) for key in ("arabic", "english", "source_id"))
            for r in result["records"]
        ),
        f"explicit payload-free gap [{start},{end})",
    )


def check_event_provenance(trace):
    emitted = set()
    for result in trace:
        attempts = {attempt["attempt"]: attempt for attempt in result["attempts"]}
        for event in result["events"]:
            producer = attempts.get(event.get("attempt"))
            check(producer is not None, "emission has no matching attempt")
            check(event["record_id"] in producer["event_ids"], "attempt omits its emitted record ID")
            check(event["record_id"] not in emitted, "emission record ID was reused")
            check(set(event.get("replaces", ())) <= emitted, "revision references an unknown record")
            emitted.add(event["record_id"])
        for record in result["records"]:
            check(record.get("attempt") in attempts, "current record has no matching attempt")
            check(record["record_id"] in emitted, "current record missing from event history")


def valid(session, index, words, trace):
    result = execute(session, words, trace, LOOKUP_BOTH, FULL_FINAL)
    check_valid(index, result)
    check(len(result["attempts"]) == 1, "healthy case retried unexpectedly")


def empty_then_success(session, index, words, trace):
    result = execute(session, words, trace, LOOKUP_BOTH, {"content": ""}, FULL_FINAL)
    check_valid(index, result)
    check(len(result["attempts"]) == 2, "empty first final did not get one retry")
    check(
        result["attempts"][0].get("status") == "empty",
        "first empty attempt missing from trace",
    )
    gap_ids = {
        r["record_id"]
        for r in result["events"]
        if r.get("attempt") == 1 and r["kind"] == "gap"
    }
    check(bool(gap_ids), "first empty final did not emit an explicit gap")
    check(
        any(r.get("attempt") == 2 and gap_ids.intersection(r.get("replaces", ()))
            for r in result["records"]),
        "retry did not revise an emitted gap",
    )
    verified = next(r for r in result["records"] if r.get("status") == "verified")
    check(verified.get("attempt") == 1, "retry discarded an already validated source record")


def empty_gap(session, index, words, trace):
    result = execute(session, words, trace, {"content": ""}, {"content": ""})
    check(len(result["attempts"]) == 2, "empty output did not get exactly one retry")
    check_gap(result, 0, 4)
    check_gap(result, 31, 45)


def malformed_gap(session, index, words, trace):
    result = execute(
        session,
        words,
        trace,
        LOOKUP_BOTH,
        {"content": "{malformed first final"},
        {"content": "[malformed retry"},
    )
    check(
        [a["status"] for a in result["attempts"]] == ["malformed", "malformed"],
        "malformed final did not preserve both attempts in the trace",
    )
    check_verified_and_held(index, result)
    for start, end in ((0, 4), (16, 22), (31, 45)):
        check_gap(result, start, end)


def duplicate_lookup(session, index, words, trace):
    result = execute(
        session,
        words,
        trace,
        LOOKUP_BOTH,
        call_response(lookup_call("duplicate-verse", VERIFIED)),
        FULL_FINAL,
    )
    check_valid(index, result)
    matching = [r for r in result["receipts"] if (r["hint_start"], r["hint_end"]) == VERIFIED]
    check(len(matching) == 2, "duplicate tool request missing from trace")
    first, second = matching
    check(not first["cached"] and second["cached"], "duplicate lookup did not use cached evidence")
    check(second["reused_from_call_id"] == first["call_id"], "duplicate cache receipt mismatch")
    check(first["result"] == second["result"], "duplicate cache changed the source result")


def later_words(session, index, words, trace):
    initial = execute(
        session,
        words[:31],
        trace,
        LOOKUP_BOTH,
        final_response(INTRO, VERSE, BETWEEN, HOLD),
        suspected=OPEN_SUSPECTED,
    )
    check_verified_and_held(index, initial)
    check(not any(r["end"] > 31 for r in initial["records"]), "caption used unseen words")
    repeat = call_response(lookup_call("same-partial", PARTIAL))
    unchanged = execute(
        session,
        words[:31],
        trace,
        repeat,
        final_response(INTRO, VERSE, BETWEEN, HOLD),
        suspected=OPEN_SUSPECTED,
    )
    check_verified_and_held(index, unchanged)
    held_calls = [r for r in unchanged["receipts"] if (r["hint_start"], r["hint_end"]) == PARTIAL]
    check(len(held_calls) == 2 and held_calls[-1]["cached"], "hold reran without new words")
    update = execute(
        session,
        words,
        trace,
        call_response(lookup_call("new-words", PARTIAL)),
        FULL_FINAL,
        suspected=OPEN_SUSPECTED,
    )
    check_valid(index, update)
    held_calls = [r for r in update["receipts"] if (r["hint_start"], r["hint_end"]) == PARTIAL]
    check(len(held_calls) == 3 and not held_calls[-1]["cached"], "new words did not recheck the hold")
    check(
        held_calls[-1]["result"].get("status") in {"held", "unresolved"},
        "append resolved an incomplete quotation without evidence",
    )


def unrelated_words(session, index, words, trace):
    initial = execute(
        session, words[:31], trace, LOOKUP_BOTH, final_response(INTRO, VERSE, BETWEEN, HOLD)
    )
    check_verified_and_held(index, initial)
    update = execute(
        session,
        words,
        trace,
        call_response(lookup_call("closed-range", PARTIAL)),
        FULL_FINAL,
    )
    check_valid(index, update)
    held_calls = [r for r in update["receipts"] if (r["hint_start"], r["hint_end"]) == PARTIAL]
    check(len(held_calls) == 2 and held_calls[-1]["cached"], "closed hold reran for unrelated words")


def generated_overlap(session, index, words, trace):
    unsafe = final_response(
        INTRO,
        model_span("quran", *VERIFIED, text=GENERATED),
        model_span("commentary", 16, 27, text=GENERATED),
        model_span("quran", *PARTIAL, text=GENERATED, source_id="17:36"),
        RETURN,
    )
    result = execute(session, words, trace, LOOKUP_BOTH, unsafe, unsafe)
    check_verified_and_held(index, result)
    for snapshot in trace:
        check(GENERATED not in json.dumps(snapshot["events"]), "generated quote text escaped into an event")
        check(
            not any(
                r["kind"] == "commentary" and r["start"] < PARTIAL[1] and r["end"] > PARTIAL[0]
                for r in snapshot["events"]
            ),
            "commentary overlapping pending scripture became an emission",
        )


def no_retry_without_boundary(session, index, words, trace):
    result = execute(session, words, trace, {"content": ""}, speech_boundary=False)
    check(len(result["attempts"]) == 1, "retry ran before a speech boundary")
    check_gap(result, 0, 4)


CASES = (
    valid,
    empty_then_success,
    empty_gap,
    malformed_gap,
    duplicate_lookup,
    later_words,
    unrelated_words,
    generated_overlap,
    no_retry_without_boundary,
)


def accepted_trace_path(raw_path):
    path = raw_path.resolve()
    check(
        not any((parent / ".git").exists() for parent in path.parents),
        "trace destination is inside a Git checkout",
    )
    check(not raw_path.is_symlink(), "trace destination is a symbolic link")
    check(not path.exists(), "trace destination already exists")
    return path


def save_trace(path, document):
    raw = (json.dumps(document, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    with os.fdopen(os.open(path, flags, 0o600), "wb") as stream:
        os.fchmod(stream.fileno(), 0o600)
        stream.write(raw)
    return hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("bundle", "audio", "track", "trace"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    args = parser.parse_args()
    summary = {
        "fixture": {
            "scope": "scripted harness acceptance",
            "audio_sha256": AUDIO_SHA256,
            "track_sha256": TRACK_SHA256,
            "source_index_sha256": INDEX_SHA256,
            "source_start_ms": SOURCE_START_MS,
            "source_end_ms": SOURCE_END_MS,
        },
        "checks": {case.__name__: {"status": "UNRUN"} for case in CASES},
    }
    try:
        from offline_caption import CaptionSession

        trace_path = accepted_trace_path(args.trace)
        manifest = json.loads((args.bundle / "manifest.json").read_bytes())
        check(manifest.get("index_sha256") == INDEX_SHA256, "frozen bundle manifest digest")
        index = open_full_index(args.bundle / "sources.sqlite", INDEX_SHA256)
        words = timed_input(args.audio, args.track)
        summary["fixture"].update(script_sha256=file_digest(Path(__file__)), word_count=len(words))
        results = {}
        diagnostics = {}
        for case in CASES:
            trace = []
            results[case.__name__] = trace
            try:
                case(CaptionSession(index), index, words, trace)
                check_event_provenance(trace)
            except CheckFailure as exc:
                summary["checks"][case.__name__] = {"status": "FAIL", "check": str(exc)}
            except Exception as exc:
                summary["checks"][case.__name__] = {"status": "FAIL", "error": type(exc).__name__}
                diagnostics[case.__name__] = traceback.format_exc()
            else:
                summary["checks"][case.__name__] = {"status": "PASS"}

        summary["trace_sha256"] = save_trace(
            trace_path, {**summary, "runs": results, "diagnostics": diagnostics}
        )
    except CheckFailure as exc:
        summary["error"] = str(exc)
    except (ImportError, ValueError, OSError) as exc:
        summary["error"] = type(exc).__name__

    print(json.dumps(summary, indent=2))
    return int("error" in summary or any(r["status"] != "PASS" for r in summary["checks"].values()))



if __name__ == "__main__":
    raise SystemExit(main())
