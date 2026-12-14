"""Replay the frozen DAR development excerpt at 1× through Nano and scripted captions."""

import argparse
from collections import Counter
from dataclasses import asdict
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re
import sys
import time

from full_source_index import open_full_index
from rolling_caption import AudioBlock, RollingCaption
from rolling_caption_timing import timing_report
from tolerant_lookup import words as normalized_words
from training.reference_writer import _write_private
from verify_dar_caption_harness import (
    INDEX_SHA256, PARTIAL, REPO_ROOT, SOURCE_END_MS, SOURCE_START_MS, VERIFIED, timed_input,
)


NANO_REVISION = "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8"
NANO_WEIGHTS_SHA256 = "4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14"
NANO_FILES = {
    "config.json": "257e3681520efc671c34dc065cb04efdb93cb0688ace7654ea2662e5ee506d95",
    "generation_config.json": "66f1c7bee7c16a0ec29b660a9c178693aa3aebc527b5b49491eae5485f947bf4",
    "processor_config.json": "c6b8badb39b4621af0348edf9c2fca088ff178d8b6e664933c5023ced493b773",
    "chat_template.jinja": "54a355aeca36937a3152140f93316847497717c68bdcbd534ec0db154812746c",
    "tokenizer.json": "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5",
    "tokenizer_config.json": "9acb489676f6933e83f121cb0974d1f055b283dca5b7bf7c99cc647c7942abc3",
    "special_tokens_map.json": "d385b32b139031cd70ae6d5010b6ad47803e4e5e672418a8e2a10353eddb09bf",
    "alignment_tokenizer/tokenizer.json": "f8cc0473d6eddf38289a2084c3a12bbf211911ff95819fe5f3ee43c113bb1587",
    "alignment_tokenizer/tokenizer_config.json": "0c661b8af99274bf302673793b8e85ae90050d330a8be42cf121f61c64c75f68",
    "model.safetensors": NANO_WEIGHTS_SHA256,
}
RATE = 16_000
BYTES_PER_FRAME = 4
WINDOWS_MS = ((0, 7000), (6250, 14_000), (13_250, 21_000), (20_250, 28_000), (27_250, 30_000))
QUOTES = (VERIFIED, PARTIAL)
INDEXED_WORD = re.compile(r"^[0-9]+ (\S+)$")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def checked_nano(directory):
    metadata = directory / ".cache/huggingface/download/model.safetensors.metadata"
    if metadata.read_text().splitlines()[0] != NANO_REVISION:
        raise ValueError("Expected the Hugging Face snapshot receipt for pinned stock Nano")
    for filename, expected in NANO_FILES.items():
        with (directory / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError("Stock Nano artifact digest changed")


def alignment(reference, hypotheses):
    """Use archived source words as a timing proxy and scripted-fixture cue map."""
    left = [normalized_words(word) for word in reference]
    right = [normalized_words(word) for word in hypotheses]
    positions = {}
    for action, i, j, a, b in SequenceMatcher(None, left, right, autojunk=False).get_opcodes():
        # A single lexical substitution can still have a stable
        # source slot when both adjacent anchors agree. Matching carries no caption credit.
        if action == "equal" or (action == "replace" and j - i == b - a == 1 and i > 0 and j < len(left)):
            positions.update(zip(range(i, j), range(a, b)))
    return positions


class ScriptedDarPolicy:
    """Protect independently located source spans in this deterministic development check."""

    def __init__(self, reference):
        self.reference = reference
        self.spans = {}

    def suspect(self, indexed, _block):
        positions = alignment(self.reference, [item.text for item in indexed])
        for first, stop in QUOTES:
            observed = [positions[index] for index in range(first, stop) if index in positions]
            prior = self.spans.get(first)
            if len(observed) < 3 or (prior is not None and prior[2]):
                continue
            begin = min(observed) if prior is None else prior[0]
            following = next((positions[index] for index in range(stop, len(self.reference))
                              if index in positions), None)
            if following is not None:
                # Unmatched words between the quote and the next independent
                # commentary anchor stay inside the hold.
                end, closed = following, True
            elif stop - 1 in positions:
                end, closed = positions[stop - 1] + 1, True
            else:
                end, closed = len(indexed), False
            self.spans[first] = begin, end, closed
        # A numeric end replaces the previous bound when another block adds
        # in-quote words. The separate closed flag controls future alignment.
        return [("quran", begin, end) for begin, end, _ in self.spans.values()]

    def __call__(self, messages):
        tokens = [match.group(1) for line in messages[1]["content"].splitlines()
                  if (match := INDEXED_WORD.fullmatch(line))]
        targets = sorted((start, end) for start, end, _ in self.spans.values())
        if targets and messages[-1]["role"] == "user":
            return {"content": "", "tool_calls": [
                {"type": "function", "id": f"fixture-{start}-{end}", "function": {
                    "name": "lookup_quran",
                    "arguments": json.dumps({"first_word_id": start, "last_word_id": end - 1}),
                }}
                for start, end in targets
            ]}
        spans = []
        cursor = 0
        for start, end in targets:
            if cursor < start:
                spans.append({"kind": "commentary", "first_word_id": cursor, "last_word_id": start - 1,
                              "text": "Scripted commentary marker."})
            spans.append({"kind": "quran", "first_word_id": start, "last_word_id": end - 1})
            cursor = end
        if cursor < len(tokens):
            spans.append({"kind": "commentary", "first_word_id": cursor, "last_word_id": len(tokens) - 1,
                          "text": "Scripted commentary marker."})
        return {"content": json.dumps({"spans": spans})}


def test_schedule(raw):
    blocks = [
        AudioBlock(sequence, SOURCE_START_MS + start, SOURCE_START_MS + end,
                   raw[start * 16 * BYTES_PER_FRAME:end * 16 * BYTES_PER_FRAME],
                   speech_boundary=sequence == len(WINDOWS_MS) - 1)
        for sequence, (start, end) in enumerate(WINDOWS_MS)
    ]
    silent = AudioBlock(5, SOURCE_END_MS, SOURCE_END_MS + 1000, b"\0" * RATE * BYTES_PER_FRAME,
                        silent=True, speech_boundary=True)
    eof = AudioBlock(6, SOURCE_END_MS + 1000, SOURCE_END_MS + 1000, b"", end_of_stream=True)
    # A future block and its retry arrive while block 1 is still missing.
    return (
        (7000, blocks[0]), (7250, blocks[0]), (21_000, blocks[2]), (21_250, blocks[2]),
        (21_800, blocks[1]), (28_000, blocks[3]), (30_000, blocks[4]), (31_000, silent),
        (31_100, eof), (31_250, eof),
    )


def check_trace(arrivals, processed, emissions, records, decoded):
    statuses = [row["status"] for row in arrivals]
    if statuses.count("duplicate") != 3 or statuses[2] != "buffered":
        raise ValueError("The rolling input did not preserve duplicate and delayed delivery behavior")
    if [row["sequence"] for row in processed] != list(range(7)) or decoded != list(range(5)):
        raise ValueError("A numbered block drained out of order or ran extra Nano inference")
    if [row["sequence"] for row in arrivals[4]["processed"]] != [1, 2]:
        raise ValueError("Closing the delayed gap did not drain the waiting block in order")
    verse = [row for row in emissions if row.get("status") == "verified" and row.get("source_id") == "41:20"]
    if len(verse) != 1:
        raise ValueError("The full quoted verse did not reach the chronological output exactly once")
    if any(row.get("source_id") == "17:36" and row["status"] == "verified" for row in emissions):
        raise ValueError("The partial verse was incorrectly completed")
    if not any(row["kind"] == "quran" and row["status"] == "held" and row["start"] > verse[0]["start"]
               for row in records):
        raise ValueError("The final state lacks an explicit hold for the unresolved quotation")
    last = records[-1]
    if (
        last["kind"] != "commentary" or last["status"] != "translated"
        or not any(row["record_id"] == last["record_id"] for row in processed[4]["events"])
    ):
        raise ValueError("The final speech block did not release the remaining scripted commentary")
    if processed[5]["events"] or processed[6]["events"]:
        raise ValueError("Silence or the finished EOF emitted an extra caption")


def run(args):
    import numpy as np
    import torch

    sys.path.insert(0, str(REPO_ROOT / "replay"))
    from prepare import load_nano
    from youtube_compare import timed_words

    reference = timed_input(args.audio, args.track)
    track = [(stamp, token) for stamp, token in timed_words(json.loads(args.track.read_bytes()))
             if SOURCE_START_MS <= stamp < SOURCE_END_MS]
    raw = args.audio.read_bytes()
    checked_nano(args.nano)
    index = open_full_index(args.bundle / "sources.sqlite", INDEX_SHA256)
    torch.set_num_threads(4)

    initialized_at = time.monotonic()
    input_start = initialized_at if args.temperature == "cold" else None
    waveform = np.concatenate((np.frombuffer(raw, dtype="<f4"), np.zeros(RATE, dtype=np.float32)))
    nano = load_nano(waveform, RATE, args.nano)
    if args.temperature == "warm":
        nano(len(waveform) - RATE, len(waveform))
        input_start = time.monotonic()
    setup_s = time.monotonic() - initialized_at

    decoded = []

    def decode(block):
        decoded.append(block.sequence)
        start = (block.start_ms - SOURCE_START_MS) * 16
        end = (block.end_ms - SOURCE_START_MS) * 16
        if waveform[start:end].tobytes() != block.audio:
            raise ValueError("Numbered block bytes differ from the frozen audio slice")
        return nano(start, end).split()

    policy = ScriptedDarPolicy(reference)
    engine = RollingCaption(index, decode, policy, source_origin_ms=SOURCE_START_MS,
                            monotonic_origin=input_start, suspect=policy.suspect)
    arrivals = []
    for arrival_ms, block in test_schedule(raw):
        time.sleep(max(0, input_start + arrival_ms / 1000 - time.monotonic()))
        observed = round((time.monotonic() - input_start) * 1000)
        arrivals.append({"sequence": block.sequence, "arrived_at_ms": observed, **engine.submit(block)})
    processed = [entry for arrival in arrivals for entry in arrival["processed"]]
    emissions = [event for entry in processed for event in entry["events"]]
    records = engine.records
    failure = None
    try:
        check_trace(arrivals, processed, emissions, records, decoded)
    except ValueError as error:
        failure = str(error)

    positions = alignment(reference, [word.text for word in engine.words])
    timestamp_counts = Counter(stamp for stamp, _ in track)
    opportunities = [{
        "word_id": index,
        "onset_s": (stamp - SOURCE_START_MS) / 1000 if timestamp_counts[stamp] == 1 else None,
        "caption_word_id": positions.get(index),
    } for index, (stamp, _) in enumerate(track)]
    timed_events = []
    for event in emissions:
        spoken_ids = list(range(*VERIFIED)) if event.get("source_id") == "41:20" else []
        spoken_ids = [word for word in spoken_ids if positions.get(word) in range(event["start"], event["end"])]
        timed_events.append({
            **event, "emitted_at_s": input_start + event["emitted_at_ms"] / 1000,
            "meaning_word_ids": spoken_ids,
        })
    timing = timing_report(opportunities, timed_events, input_start_s=input_start,
                           clock_kind="proxy", temperature=args.temperature)
    receipt = {
        "scope": "1x stock Nano and scripted caption fixture with archived cue proxies",
        "clock_origin_monotonic_s": input_start, "temperature": args.temperature,
        "setup_s": setup_s, "acceptance_failure": failure,
        "input_duration_s": len(raw) / RATE / BYTES_PER_FRAME,
        "audio_sha256": sha256_bytes(raw), "track_sha256": sha256_bytes(args.track.read_bytes()),
        "source_index_sha256": index.digest, "nano_revision": NANO_REVISION,
        "nano_weights_sha256": NANO_WEIGHTS_SHA256, "arrivals": arrivals, "emissions": emissions,
        "attempts": engine.attempts, "receipts": engine.receipts, "records": records,
        "input_words": [asdict(word) for word in engine.words], "timing": timing,
    }
    output = (json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    _write_private(args.trace, output)
    if failure:
        raise ValueError(failure)
    return {
        "trace_sha256": sha256_bytes(output), "temperature": args.temperature,
        "numbered_blocks": len(processed), "nano_decodes": len(decoded),
        "capture_records": len(emissions), "final_caption_kinds": dict(Counter(row["kind"] for row in records)),
        "timing": {field: timing[field] for field in (
            "scored_words", "delivered_words", "missed_words", "uncertain_onsets", "within_10s",
            "within_15s", "delivered_p50_s", "delivered_p95_s",
        )},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audio", "track", "bundle", "nano", "trace"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--temperature", choices=("warm", "cold"), default="warm")
    args = parser.parse_args()
    try:
        summary = run(args)
    except (ValueError, OSError, KeyError, TypeError, ImportError) as error:
        parser.exit(1, f"Rolling DAR fixture failed ({type(error).__name__}).\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
