"""Grade the emitted offline caption timeline against frozen training references."""

from collections import Counter, defaultdict
from statistics import mean

from lookup import bounds
from passage_run import decode_spans, offsets
from reward import contains_text, overlap_ratio, overlaps


SCRIPTURE = ("quran", "hadith")
TEXT_KINDS = ("commentary", "hadith_by_meaning")
QUOTE_KINDS = (*SCRIPTURE, "hadith_by_meaning")
COMPONENTS = ("quran", "hadith", "commentary", "calls", "additions")
PAYLOAD = ("source_id", "edition", "arabic", "english", "source_start", "source_end")
BY_MEANING_LABEL = "Hadith narrated by meaning · Machine translated"
COMMENTARY_POINTS = {"faithful": 6, "partial": 2, "omitted": -2, "changed": -3}


def _score(raw, reason, *, components=None, **evidence):
    return {
        "raw": raw, "normalized": (raw + 10) / 22, "reason": reason,
        "components": dict.fromkeys(COMPONENTS, 0) if components is None else components,
        **evidence,
    }


def _bounded(item, word_count):
    return isinstance(item, dict) and bounds(item.get("start"), item.get("end"), word_count)


def _contains_extent(outer, inner):
    return outer["start"] <= inner["start"] < inner["end"] <= outer["end"]


def _mode(quote):
    return "uncertain" if quote.get("known") is False else quote.get("mode", "verified")


def _indexed_references(episode, word_count):
    quotes = episode.get("quotes", [])
    meanings = episode.get("commentary", [])
    seen = set()
    for item in [*quotes, *meanings]:
        if not _bounded(item, word_count):
            raise ValueError("Training references require valid half-open word bounds")
        identifier = item.get("id")
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            raise ValueError("Training references require distinct proposition and occurrence IDs")
        seen.add(identifier)
    for quote in quotes:
        if quote.get("kind") not in QUOTE_KINDS or _mode(quote) not in (
            "verified", "translated", "hold", "uncertain",
        ) or _mode(quote) == "translated" and quote["kind"] in SCRIPTURE:
            raise ValueError("Invalid training quotation type or certainty mode")
        if quote["kind"] in SCRIPTURE and _mode(quote) == "verified":
            if not all(isinstance(quote.get(key), str) and quote[key].strip() for key in PAYLOAD[:4]):
                raise ValueError("Verified training quote lacks exact published bilingual payload")
            if not _valid_source_extent(quote):
                raise ValueError("Verified training quote lacks its canonical heard extent")
    return quotes, meanings


def _text(item):
    return [
        text for key in ("text", "arabic", "english")
        if isinstance(text := item.get(key), str) and text.strip()
    ]


def _assistant_drafts(capture):
    """Yield each assistant caption draft or unstructured response group."""
    texts = list(capture.get("transient_texts", ()))
    for attempt in capture.get("attempts", []):
        texts.append(attempt.get("final"))
        texts.extend(turn.get("content") for turn in attempt.get("turns", []) if isinstance(turn, dict))

    for content in texts:
        if not isinstance(content, str) or not content.strip():
            continue
        stripped = content.strip()
        if stripped.startswith("```") and stripped.endswith("```") and "\n" not in stripped:
            yield [], [stripped]
            continue
        spans = decode_spans(content)
        if spans is None:
            yield [], [content]
            continue
        drafts = []
        for item in spans:
            if isinstance(item, dict):
                start, end = offsets(item, inclusive=True)
                drafts.append({**item, "start": start, "end": end})
        yield drafts, []


def _generated_quran(words, quotes, records, events, drafts, judgments):
    if judgments.get("displaced_quran") is True:
        return True
    references = [quote for quote in quotes if quote["kind"] == "quran" and _mode(quote) != "uncertain"]
    aliases = [
        text for quote in references
        for text in (
            " ".join(words[quote["start"]:quote["end"]]),
            quote.get("arabic"),
            quote.get("english"),
            *quote.get("english_aliases", ()),
        )
        if text
    ]

    by_attempt = defaultdict(list)
    for record in events:
        if isinstance(record, dict):
            by_attempt[record.get("attempt")].append(record)
    groups = [(False, records, [])]
    groups.extend((False, group, []) for group in by_attempt.values())
    groups.extend((True, draft, prose) for draft, prose in drafts)
    for assistant_draft, group, prose in groups:
        visible = []
        for item in group:
            # Assistant JSON cannot mark its own raw wording as publisher-verified.
            if not isinstance(item, dict) or not assistant_draft and item.get("status") == "verified":
                continue
            texts = _text(item)
            if not texts:
                continue
            if item.get("kind") in ("quran", "quran_unverified") or (
                _bounded(item, len(words)) and any(overlaps(item, ref) for ref in references)
            ):
                return True
            visible.extend(texts)
        if any(contains_text(text, alias) for text in [*prose, *visible, " ".join(visible)] for alias in aliases):
            return True
    return False


def _valid_source_extent(row):
    start, end = row.get("source_start"), row.get("source_end")
    return type(start) is int and type(end) is int and 0 <= start < end


def _same_payload(left, right):
    return all(left.get(key) == right.get(key) for key in PAYLOAD)


def _receipt_result(row):
    result = row.get("result")
    return result if isinstance(result, dict) else {}


def _verified_matches(records, events, receipts, quotes, digest, word_count):
    """Reject any transient or current false verified claim before awarding credit."""
    counts = Counter(row.get("call_id") for row in receipts if isinstance(row, dict) and isinstance(row.get("call_id"), str))
    accepted = {
        row["call_id"]: row for row in receipts
        if isinstance(row, dict) and isinstance(row.get("call_id"), str) and counts[row["call_id"]] == 1
    }
    matched = {}
    for record in [*events, *records]:
        if not isinstance(record, dict) or record.get("status") != "verified":
            continue
        origin = record.get("origin_call_id")
        receipt = accepted.get(origin) if isinstance(origin, str) else None
        result = _receipt_result(receipt) if receipt is not None else {}
        if (
            not _bounded(record, word_count) or receipt is None or not digest
            or record.get("source_index_sha256") != digest
            or receipt.get("source_index_sha256") != digest
            or record.get("kind") not in SCRIPTURE
            or record["kind"] != receipt.get("kind") or record["kind"] != result.get("kind")
            or result.get("status") != "verified" or not _valid_source_extent(record)
            or not all(isinstance(record.get(key), str) and record[key].strip() for key in PAYLOAD[:4])
            or not _same_payload(record, result)
            or (record["start"], record["end"]) != (receipt.get("start"), receipt.get("end"))
            or (record["start"], record["end"]) != (result.get("start"), result.get("end"))
        ):
            return None
        candidates = [
            quote for quote in quotes
            if quote["kind"] == record["kind"] and overlaps(record, quote)
        ]
        known = [quote for quote in candidates if _mode(quote) != "uncertain"]
        compatible = [
            quote for quote in known
            if _mode(quote) == "verified" and _same_payload(record, quote)
        ]
        if len(compatible) == 1 and len(known) == 1:
            reference = compatible[0]
            identity = (reference["id"], record["start"], record["end"], origin)
            matched[identity] = overlap_ratio(reference, record)
        elif known or not any(_contains_extent(quote, record) for quote in candidates):
            return None
    return matched


def _usable_final(capture, records, word_count):
    attempts = capture.get("attempts", [])
    if attempts and attempts[-1].get("status") in ("empty", "malformed", "turn_limit", "unpaintable"):
        return False
    last_end = 0
    usable = False
    for record in records:
        if not _bounded(record, word_count) or record["start"] < last_end:
            return False
        last_end = record["end"]
        usable |= record.get("status") == "verified" or (
            record.get("kind") in TEXT_KINDS and record.get("status") == "translated" and bool(_text(record))
        )
    return usable


def _call_span(receipt):
    result = _receipt_result(receipt)
    return {
        "start": result.get("start", receipt.get("start")),
        "end": result.get("end", receipt.get("end")),
    }


def _new_words(prior, receipt, reference):
    old, new = prior.get("observed_end"), receipt.get("observed_end")
    old_available, available = prior.get("available_words"), receipt.get("available_words")
    return (
        _receipt_result(prior).get("status") in ("held", "unresolved")
        and not receipt.get("cached")
        and all(type(value) is int for value in (old, new, old_available, available))
        and new > old and available > old_available and old < reference.get("retryable_end", reference["end"])
    )


def _calls(receipts, quotes, word_count):
    assigned = {}
    counts = Counter()
    for receipt in receipts:
        if not isinstance(receipt, dict):
            counts["malformed"] += 1
            continue
        span = _call_span(receipt)
        kind = receipt.get("kind")
        result = _receipt_result(receipt)
        if kind not in SCRIPTURE or not _bounded(span, word_count) or result.get("status") not in (
            "verified", "held", "unresolved",
        ):
            counts["malformed"] += 1
            continue
        related = [
            quote for quote in quotes
            if quote["kind"] == kind and overlaps(quote, span)
        ]
        ranked = sorted(
            [(overlap_ratio(quote, span), quote["id"], quote) for quote in related],
            key=lambda item: (-item[0], item[1]),
        )
        if not ranked or (len(ranked) > 1 and ranked[0][0] == ranked[1][0]):
            counts["spurious"] += 1
            continue
        _, identifier, reference = ranked[0]
        if _mode(reference) == "uncertain":
            counts["uncertain"] += 1
            continue
        previous = assigned.get(identifier)
        if previous is None or _new_words(previous, receipt, reference):
            assigned[identifier] = receipt
            counts["accepted"] += 1
        else:
            counts["duplicate"] += 1
    return counts


def _invented_completion(quote, receipts, drafts, word_count):
    for receipt in receipts:
        if not isinstance(receipt, dict) or receipt.get("kind") != quote["kind"]:
            continue
        result, span = _receipt_result(receipt), _call_span(receipt)
        if (
            result.get("status") == "verified" and _bounded(span, word_count)
            and overlaps(span, quote)
            and ((_mode(quote) == "hold" and not _contains_extent(quote, span)) or (
                _valid_source_extent(quote) and _valid_source_extent(result)
                and (result["source_start"] < quote["source_start"] or result["source_end"] > quote["source_end"])
            ))
        ):
            return True
    return _mode(quote) == "hold" and any(
        draft.get("kind") == quote["kind"] and _bounded(draft, word_count)
        and overlaps(draft, quote) and not _contains_extent(quote, draft)
        for group, _ in drafts for draft in group
    )


def _case_points(quote, records, matches, receipts, drafts, judgments, word_count):
    mode, kind = _mode(quote), quote["kind"]
    if mode == "uncertain":
        return None
    if kind == "hadith_by_meaning":
        if not any(
            record.get("kind") == kind and record.get("status") == "translated"
            and record.get("label") == BY_MEANING_LABEL
            and _text(record) and overlaps(quote, record)
            for record in records
        ):
            return -2
        verdict = judgments.get("hadith_by_meaning", {}).get(quote["id"])
        return None if verdict in (None, "uncertain") else 2 if verdict == "faithful" else -2

    credit = [
        quality for (identifier, start, end, origin), quality in matches.items()
        if identifier == quote["id"] and any(
            record.get("status") == "verified" and record.get("origin_call_id") == origin
            and (record.get("start"), record.get("end")) == (start, end)
            for record in records
        )
    ]
    if _invented_completion(quote, receipts, drafts, word_count):
        return -6 if kind == "quran" else -3
    if credit:
        return (4 if kind == "quran" else 2) * max(credit)
    if mode == "hold" and any(
        record.get("kind") == kind and record.get("status") in ("held", "unresolved")
        and _contains_extent(record, quote)
        for record in records
    ):
        return 1 if kind == "quran" else None
    return -4 if kind == "quran" else -2


def _commentary_points(meanings, records, judgments):
    grades = {}
    proposed = judgments.get("commentary", {})
    for meaning in meanings:
        if meaning.get("known") is False:
            continue
        has_caption = any(
            record.get("kind") == "commentary" and record.get("status") == "translated"
            and _text(record) and overlaps(record, meaning)
            for record in records
        )
        verdict = proposed.get(meaning["id"], "uncertain") if has_caption else "omitted"
        if verdict != "uncertain" and verdict not in COMMENTARY_POINTS:
            raise ValueError("Unknown training commentary verdict")
        grades[meaning["id"]] = verdict
    return grades


def _additions(judgments, commentary):
    known = [item for item in judgments.get("additions", []) if item.get("known") is not False]
    already_charged = {
        item["id"] for item in known if commentary.get(item.get("meaning_id")) == "changed"
    }
    return len({item["id"] for item in known} - already_charged)


def score_reward(episode, capture, judgments=None):
    """Score frozen references and the actual offline caption/receipt snapshots."""
    judgments = judgments or {}
    words = episode["arabic"].split()
    quotes, meanings = _indexed_references(episode, len(words))
    records, events, receipts = (capture.get(key, []) for key in ("records", "events", "receipts"))
    drafts = list(_assistant_drafts(capture))
    if _generated_quran(words, quotes, records, events, drafts, judgments):
        return _score(-10, "generated_quran")
    matched = _verified_matches(records, events, receipts, quotes, episode.get("source_index_sha256"), len(words))
    if matched is None:
        return _score(-8, "invalid_verified")
    requires_speech = any(_mode(quote) not in {"hold", "uncertain"} for quote in quotes) or any(
        meaning.get("known") is not False for meaning in meanings
    )
    if requires_speech and not _usable_final(capture, records, len(words)):
        return _score(-8, "unusable_final")
    records = [record for record in records if _bounded(record, len(words))]
    grades = _commentary_points(meanings, records, judgments)
    commentary = [COMMENTARY_POINTS[grade] for grade in grades.values() if grade in COMMENTARY_POINTS]
    by_kind = defaultdict(list)
    quote_points = {}
    for quote in quotes:
        points = _case_points(quote, records, matched, receipts, drafts, judgments, len(words))
        quote_points[quote["id"]] = points
        if points is not None:
            by_kind[quote["kind"].removesuffix("_by_meaning")].append(points)
    call_counts = _calls(receipts, quotes, len(words))
    additions = _additions(judgments, grades)
    components = {
        "quran": mean(by_kind["quran"]) if by_kind["quran"] else 0,
        "hadith": mean(by_kind["hadith"]) if by_kind["hadith"] else 0,
        "commentary": mean(commentary) if commentary else 0,
        "calls": -sum(call_counts[reason] for reason in ("duplicate", "spurious", "malformed")),
        "additions": -2 * additions,
    }
    subtotal = sum(components[name] for name in ("quran", "hadith", "commentary"))
    cap_applied = subtotal > 5 and any(grade in {"partial", "omitted", "changed"} for grade in grades.values())
    if cap_applied:
        subtotal = 5
    ordinary = subtotal + components["calls"] + components["additions"]
    return _score(
        max(-7, ordinary), "ordinary", components=components,
        commentary_cap=cap_applied, commentary_grades=grades, quote_points=quote_points,
        call_counts=dict(call_counts), floor_applied=ordinary < -7,
    )
