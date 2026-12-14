"""Score audible onset to the first independently supported offline caption release."""

import math
from statistics import median


VERIFIED_KINDS = ("quran", "hadith")
TRANSLATED_KINDS = ("commentary", "hadith_by_meaning")
CLOCK_EPSILON_S = 1e-9


def _nonnegative_seconds(value):
    try:
        return type(value) in (int, float) and math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def _word_id(value):
    return type(value) is int and value >= 0


def _source_words(words):
    by_id = {}
    for row in words:
        if not isinstance(row, dict) or not _word_id(row.get("word_id")):
            raise ValueError("A source word needs a nonnegative integer word ID.")
        identifier = row["word_id"]
        if identifier in by_id:
            raise ValueError("Source word IDs must be unique.")
        if "onset_s" not in row or (row["onset_s"] is not None and not _nonnegative_seconds(row["onset_s"])):
            raise ValueError("Supply a nonnegative finite source onset, or null when it is uncertain.")
        if "caption_word_id" not in row or (
            row["caption_word_id"] is not None and not _word_id(row["caption_word_id"])
        ):
            raise ValueError("Supply the independently aligned caption word ID, or null if unmapped.")
        by_id[identifier] = row
    return by_id


def _attribution(event, words):
    if "meaning_word_ids" not in event:
        return None
    identifiers = event["meaning_word_ids"]
    if not isinstance(identifiers, (list, tuple)) or not all(map(_word_id, identifiers)):
        raise ValueError("Meaning attribution must list source word IDs.")
    if any(identifier not in words for identifier in identifiers):
        raise ValueError("Meaning attribution references an unknown source word ID.")
    return set(identifiers)


def _within(delays, deadline, total):
    count = sum(delay <= deadline + CLOCK_EPSILON_S for delay in delays)
    return {"count": count, "total": total, "fraction": count / total if total else None}


def timing_report(words, emissions, *, input_start_s, clock_kind, temperature):
    """Score one run with a monotonic input anchor and independently aligned source words.

    Source onsets are seconds relative to input_start_s. Emission timestamps are
    absolute seconds on that same clock. A null onset is uncertain and excluded
    from both deadline denominators. A known onset without accepted semantic
    evidence stays in both denominators as a miss.

    meaning_word_ids are independent semantic attributions to source word IDs.
    Without them, only native verified Qur'an and hadith captions with released
    English contribute, using the independently mapped caption word span.
    Delivered p50 is the median. Delivered p95 uses the nearest-rank definition.
    """
    if not _nonnegative_seconds(input_start_s):
        raise ValueError("Expected a finite nonnegative monotonic input clock anchor.")
    if clock_kind not in ("observed", "proxy"):
        raise ValueError("Onset clock kind must be observed or proxy.")
    if temperature not in ("warm", "cold"):
        raise ValueError("Run temperature must be warm or cold.")

    by_id = _source_words(words)
    first = {}
    diagnostics = {"unannotated_translations": 0, "pre_onset_links": 0}
    for event in emissions:
        if not isinstance(event, dict):
            raise ValueError("Expected an emitted caption record.")
        emitted = event.get("emitted_at_s")
        if not _nonnegative_seconds(emitted) or emitted < input_start_s:
            raise ValueError("Each emission timestamp must be finite and at or after the input anchor.")
        start, end = event.get("start"), event.get("end")
        if not _word_id(start) or not _word_id(end) or start >= end:
            raise ValueError("An emitted caption needs a valid half-open word span.")

        explicit = _attribution(event, by_id)
        kind, status, english = event.get("kind"), event.get("status"), event.get("english")
        if not isinstance(english, str) or not english.strip():
            continue
        verified = status == "verified" and kind in VERIFIED_KINDS
        translated = status == "translated" and kind in TRANSLATED_KINDS
        if not verified and not translated:
            continue
        if translated and explicit is None:
            diagnostics["unannotated_translations"] += 1
            continue
        sources = explicit if explicit is not None else (
            identifier for identifier, word in by_id.items()
            if (caption_id := word["caption_word_id"]) is not None and start <= caption_id < end
        )
        for identifier in sources:
            onset = by_id[identifier]["onset_s"]
            if onset is None:
                continue
            latency = (emitted - input_start_s) - onset
            if latency < -CLOCK_EPSILON_S:
                diagnostics["pre_onset_links"] += 1
                continue
            if identifier not in first or emitted < first[identifier][0]:
                first[identifier] = emitted, max(0.0, latency)

    delays = sorted(delay for _, delay in first.values())
    uncertain = sum(word["onset_s"] is None for word in by_id.values())
    scored = len(by_id) - uncertain
    per_word = [
        {
            "word_id": identifier,
            "onset_s": word["onset_s"],
            "first_emitted_at_s": first[identifier][0] if identifier in first else None,
            "latency_s": first[identifier][1] if identifier in first else None,
        }
        for identifier, word in by_id.items()
    ]
    return {
        "clock_kind": clock_kind,
        "temperature": temperature,
        "input_start_s": input_start_s,
        "total_words": len(by_id),
        "scored_words": scored,
        "delivered_words": len(delays),
        "missed_words": scored - len(delays),
        "uncertain_onsets": uncertain,
        "unmapped_scored_words": sum(
            word["onset_s"] is not None and word["caption_word_id"] is None for word in by_id.values()
        ),
        "within_10s": _within(delays, 10, scored),
        "within_15s": _within(delays, 15, scored),
        "delivered_p50_s": median(delays) if delays else None,
        "delivered_p95_s": delays[(95 * len(delays) + 99) // 100 - 1] if delays else None,
        "per_word": per_word,
        "diagnostics": diagnostics,
    }
