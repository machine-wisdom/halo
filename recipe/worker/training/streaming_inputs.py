"""Validate private timed Nano inputs before they reach Halo's rollout."""

from hashlib import sha256
import json
from math import isfinite

from rolling_caption import AudioBlock, _validate_decoded, _validate_source_order, append_decoded_words
from verify_rolling_dar import NANO_REVISION, NANO_WEIGHTS_SHA256


def valid_time(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def numbered(words):
    return "\n".join(f"{i} {word}" for i, word in enumerate(words))


def _validate_decode_schedule(schedule, updates, eos_sequence, end):
    if not isinstance(schedule, list) or len(schedule) != eos_sequence + 1:
        raise ValueError("Expected one decode timing per audio block and end marker")
    word_ready = {sequence: stamp for sequence, stamp, _ in updates}
    word_ready[eos_sequence] = end
    arrival = ready = 0
    for sequence, timing in enumerate(schedule):
        if not (
            isinstance(timing, list) and len(timing) == 2
            and all(valid_time(value) for value in timing)
            and timing[0] >= arrival and (sequence != eos_sequence or timing[1] == 0)
        ):
            raise ValueError("Invalid serial decode timing")
        arrival, elapsed = timing
        ready = round(max(ready, arrival) + elapsed, 6)
        if sequence in word_ready and ready != word_ready[sequence]:
            raise ValueError("Decode timing differs from the idle word availability")


def timed_episode(record, prompt):
    """Validate and normalize cumulative snapshots on a passage-relative ms clock."""
    if isinstance(record, str):
        record = json.loads(record)
    if not isinstance(record, dict):
        raise ValueError("Expected a private caption episode record")
    arabic = record.get("arabic")
    if not isinstance(arabic, str) or not arabic.strip():
        raise ValueError("Expected a private Arabic evaluator transcript")
    updates = record.get("word_updates")
    if not isinstance(updates, list) or not updates:
        raise ValueError("Expected timed word updates")
    previous, available, last_sequence = (), 0, -1
    validated = []
    for update in updates:
        if not isinstance(update, dict):
            raise ValueError("A timed update must be an object")
        words, stamp = update.get("words"), update.get("available_at_ms")
        sequence = update.get("block_sequence")
        if (
            not valid_time(stamp) or stamp < available
            or type(sequence) is not int or sequence <= last_sequence
            or not isinstance(words, list) or len(words) <= len(previous)
            or tuple(words[:len(previous)]) != previous
            or any(not isinstance(word, str) or word.split() != [word] for word in words[len(previous):])
        ):
            raise ValueError("Timed word updates must append new words in source order")
        previous, available, last_sequence = tuple(words), stamp, sequence
        validated.append((sequence, stamp, previous))
    end = record.get("input_end_at_ms")
    eos_sequence = record.get("end_block_sequence")
    if (
        not valid_time(end) or end < available or type(eos_sequence) is not int
        or eos_sequence <= last_sequence
    ):
        raise ValueError("Final timed words and end marker must match the episode")
    if "decode_schedule" in record:
        _validate_decode_schedule(record["decode_schedule"], validated, eos_sequence, end)
    first = numbered(validated[0][2])
    if record.get("prompt") != first or prompt not in (first, [{"role": "user", "content": first}]):
        raise ValueError("Expected the first timed prefix as the reset prompt")
    return record, validated, (eos_sequence, end)


def decoded_updates(decoded):
    """Rebuild availability from receipt-bound 1× arrival and local serial decode times."""
    if (decoded.get("revision"), decoded.get("weights_sha256")) != (NANO_REVISION, NANO_WEIGHTS_SHA256):
        raise ValueError("Expected pinned stock Nano decode bytes")
    blocks = decoded.get("blocks")
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("Expected a numbered Nano decode ledger")
    origin = blocks[0]["start_ms"]
    previous_block = None
    transcript_end = None
    indexed = ()
    updates = []
    schedule = []
    arrival = decoder_ready = 0
    for sequence, block in enumerate(blocks):
        eos = block["end_of_stream"]
        hypothesis = block["words"]
        incoming = block["arrival_ms"]
        elapsed = block["local_decode_ms"]
        if (
            type(eos) is not bool or type(block["sequence"]) is not int or block["sequence"] != sequence
            or eos != (sequence == len(blocks) - 1)
            or not valid_time(incoming) or incoming < max(arrival, block["end_ms"] - origin)
            or not valid_time(elapsed) or not isinstance(hypothesis, list)
            or eos and (hypothesis or elapsed or block["start_ms"] != block["end_ms"])
        ):
            raise ValueError("Invalid Nano block timing or end marker")
        span = AudioBlock(
            sequence, block["start_ms"], block["end_ms"], b"" if eos else b"placeholder",
            end_of_stream=eos,
        )
        if previous_block is not None:
            _validate_source_order(previous_block, span)
        schedule.append([incoming, elapsed])
        decoder_ready = round(max(incoming, decoder_ready) + elapsed, 6)
        words = _validate_decoded(span, hypothesis)
        indexed, fresh, _ = append_decoded_words(indexed, words, span, transcript_end)
        if words:
            transcript_end = span.end_ms
        if fresh:
            updates.append({
                "block_sequence": sequence, "available_at_ms": decoder_ready,
                "words": [word.text for word in indexed],
            })
        previous_block, arrival = span, incoming
    return {
        "word_updates": updates, "input_end_at_ms": decoder_ready,
        "end_block_sequence": sequence, "decode_schedule": schedule,
    }


def _verified_rows(directory, files, filename, id_key):
    raw = (directory / filename).read_bytes()
    if files.get(filename) != sha256(raw).hexdigest():
        raise ValueError("The private Nano packet differs from its receipt")
    rows = {}
    for line in raw.splitlines():
        row = json.loads(line)
        key = row.get(id_key)
        if not isinstance(key, str) or not key or key in rows:
            raise ValueError("The Nano packet must contain distinct episode IDs")
        rows[key] = row
    return rows


def load_streaming_sections(directory, source_sha256, *, expanded=False):
    """Join decoder-only and evaluator files by ID without exposing reference text."""
    from training.expanded_corpus import SOURCES
    allowed = SOURCES if expanded else ("DAR",)
    files = json.loads((directory / "receipt.json").read_bytes())["files"]
    sections = {}
    families = set()
    for split, section in (("training", "train"), ("validation", "test")):
        decodes = _verified_rows(directory, files, f"{split}-decodes.jsonl", "episode_id")
        references = _verified_rows(directory, files, f"{split}-evaluator.jsonl", "id")
        if not decodes or decodes.keys() != references.keys():
            raise ValueError("Nano decode and evaluator episode IDs must match within the split")
        split_families = set()
        examples = []
        for key, reference in references.items():
            if (
                reference.get("source") not in allowed or reference.get("split") != split
                or reference.get("source_index_sha256") != source_sha256
            ):
                raise ValueError("Expected a registered episode in its assigned split and source index")
            split_families.add(reference["provenance"]["family_id"])
            decode = decodes[key]
            if "word_times_ms" in reference:
                provenance = reference["provenance"]
                if (
                    not provenance.get("source_audio_sha256")
                    or decode.get("source_audio_sha256") != provenance["source_audio_sha256"]
                    or (decode["blocks"][0]["start_ms"], decode["blocks"][-1]["end_ms"])
                    != (provenance["source_start_ms"], provenance["source_end_ms"])
                ):
                    raise ValueError("Source cues and Nano decode must share the authorized audio span")
            timing = decoded_updates(decode)
            if not timing["word_updates"]:
                raise ValueError("A scored streaming episode has no recognized words")
            prompt = numbered(timing["word_updates"][0]["words"])
            record = {**reference, **timing, "prompt": prompt}
            timed_episode(record, prompt)
            examples.append({"prompt": prompt, "record": json.dumps(record, ensure_ascii=False, sort_keys=True)})
        if families & split_families:
            raise ValueError("Streaming training and validation families overlap")
        families |= split_families
        sections[section] = examples
    return sections
