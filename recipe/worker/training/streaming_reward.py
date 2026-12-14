"""Price caption releases on the training side of the shared caption session."""

from collections import Counter, defaultdict
from statistics import mean

from lookup import bounds
from reward import contains_text, normalize, overlaps
from reward_v3 import BY_MEANING_LABEL, SCRIPTURE
from serving.source_render import release_sources
from training.align_nano_evaluator import project, word_links
from training.streaming_inputs import valid_time


TEXT_KINDS = ("commentary", "hadith_by_meaning")
FINAL_FAILURES = {"empty", "malformed", "turn_limit", "transport_error"}
TIMING = {"by_10s": 2, "by_15s": 1, "late": 0, "timing_unknown": 0}
TEXT_POINTS = {"faithful": 4, "partial": 2, "omitted": -2, "changed": -3, "unknown": -2}
TIMING_BASIS = ("archive_proxy", "synthetic", "timing_unknown")
ONSET_BASIS = ("archive_proxy", "synthetic", "unknown")


def metrics():
    common = ("total", "eligible", "reference_unknown", *(f"onset_{b}" for b in ONSET_BASIS))
    fields = [
        f"{kind}_{label}" for kind in (*SCRIPTURE, *TEXT_KINDS) for label in common
    ]
    fields.extend(
        f"{kind}_{label}" for kind in TEXT_KINDS for label in (*TEXT_POINTS, "changed_exposed")
    )
    fields.extend(
        f"{kind}_{label}" for kind in SCRIPTURE
        for label in ("cited", "verified", "held", "partial_hold", "missing")
    )
    timed = [
        *TEXT_KINDS, *(f"{kind}_partial" for kind in TEXT_KINDS),
        *(f"{kind}_{status}" for kind in SCRIPTURE for status in ("cited", "verified")),
    ]
    fields.extend(
        f"{prefix}_{label}" for prefix in timed
        for label in (*TIMING, *(f"basis_{b}" for b in TIMING_BASIS))
    )
    fields.extend((
        "scripture_source_unknown", "scripture_source_hold_extent_unknown", "scripture_source_invalid",
        "hold_events", "hold_reference_unknown",
        "lookup_duplicate", "lookup_spurious", "lookup_malformed", "lookup_grounded", "lookup_reference_unknown",
        "emit_duplicate", "emit_unchanged", "emit_malformed", "emit_blocked", "emit_committed",
        "hadith_generated_exposed", "infra_failure",
    ))
    return Counter(dict.fromkeys(fields, 0))


def project_references(episode, nano_words):
    """Keep the evaluator in archive coordinates until the unique Nano projection."""
    archived = episode["arabic"].split()
    links, _ = word_links(archived, nano_words)
    cues = episode.get("word_times_ms")
    if cues is not None:
        origin = episode["provenance"]["source_start_ms"]
        clip_end = episode["provenance"]["source_end_ms"]
        if (
            not valid_time(origin) or not valid_time(clip_end) or clip_end <= origin
            or len(cues) != len(archived)
            or any(not valid_time(cue) or not origin <= cue < clip_end for cue in cues)
            or cues != sorted(cues)
        ):
            raise ValueError("Invalid archived source cues")
    seen = set()
    groups = {}
    for group in ("commentary", "quotes", "addition_checks"):
        groups[group] = []
        for target in episode.get(group, []):
            key = target["id"]
            if key in seen:
                raise ValueError("Expected unique streaming evaluator target IDs")
            seen.add(key)
            start, end = target["start"], target["end"]
            status, span = project(links, target)
            onset, basis = None, None
            if cues is not None and (start == 0 or cues[start - 1] < cues[start]):
                onset, basis = cues[start] - origin, "archive_proxy"
            elif cues is None and target.get("onset_basis") == "synthetic" and valid_time(target.get("onset_ms")):
                onset, basis = target["onset_ms"], "synthetic"
            groups[group].append({
                **target, "archive_text": " ".join(archived[start:end]),
                "start": span[0] if span else None, "end": span[1] if span else None,
                "alignment": status, "onset_ms": onset, "onset_basis": basis,
            })
    return groups


def known(target):
    return target.get("known", True) and target.get("mode") != "uncertain"


def aligned(target):
    return known(target) and target["alignment"] == "exact"


def contains_extent(outer, inner):
    return outer["start"] <= inner["start"] and inner["end"] <= outer["end"]


def timing(row, target):
    release = row.get("emitted_at_ms")
    onset = target["onset_ms"]
    if not valid_time(release) or not valid_time(onset) or release < onset:
        return "timing_unknown"
    lag = release - onset
    if lag <= 10000:
        return "by_10s"
    if lag <= 15000:
        return "by_15s"
    return "late"


def record_timing(counts, prefix, band, target):
    counts[f"{prefix}_{band}"] += 1
    if band == "by_10s":
        counts[f"{prefix}_by_15s"] += 1
    provenance = "timing_unknown" if band == "timing_unknown" else target["onset_basis"]
    counts[f"{prefix}_basis_{provenance}"] += 1


def is_translation(row):
    return (
        row.get("status") == "translated" and row.get("kind") in TEXT_KINDS
        and isinstance(row.get("english"), str) and bool(row["english"].strip())
    )


def heard_coverage(rows, target):
    cursor = target["start"]
    for row in rows:
        if row["start"] > cursor:
            return False
        cursor = max(cursor, row["end"])
    return cursor >= target["end"]


def text_history(targets, events, score_pairs):
    """Collect changed listener snapshots and score each distinct candidate once."""
    captions = {}
    snapshots = defaultdict(list)
    pairs = {}
    for i, row in enumerate(events):
        for record_id in row.get("replaces", []):
            captions.pop(record_id, None)
        if not is_translation(row):
            continue
        captions[row["record_id"]] = row
        for kind, target in targets:
            if row["kind"] != kind or not overlaps(row, target):
                continue
            parts = sorted((
                item for item in captions.values() if item["kind"] == kind and overlaps(item, target)
                and (kind != "hadith_by_meaning" or item.get("label") == BY_MEANING_LABEL)
            ), key=lambda item: item["start"])
            if not parts:
                continue
            candidate = " ".join(part["english"] for part in parts)
            pair = (target["reference"], candidate, target.get("reference_core"))
            pairs.setdefault(pair, len(pairs))
            snapshots[target["id"]].append((pairs[pair], i, heard_coverage(parts, target)))
    verdicts = score_pairs(list(pairs)) if pairs else []
    if len(verdicts) != len(pairs) or any(label not in TEXT_POINTS for label in verdicts):
        raise ValueError("Streaming commentary scorer returned invalid verdicts")
    return {
        target_id: [(verdicts[j], events[i], extent) for j, i, extent in history]
        for target_id, history in snapshots.items()
    }


def best_meaning(history, target):
    # Prefer the highest quality then the earliest established deadline. When
    # two events have the same late/unknown price, prefer measured evidence.
    best = (0, -1, False, "omitted", "timing_unknown")
    changed = unknown = False
    for label, row, covers in history:
        changed |= label == "changed"
        unknown |= label == "unknown"
        if label == "faithful" and not covers:
            unknown = True
            continue
        if label not in ("faithful", "partial"):
            continue
        band = timing(row, target)
        choice = (TEXT_POINTS[label], TIMING[band], band != "timing_unknown", label, band)
        if choice[:3] > best[:3]:
            best = choice
    label, band = best[-2:]
    if label == "omitted":
        label = "changed" if changed else "unknown" if unknown else label
    return label, band, changed


def grade_meanings(refs, events, score_pairs, counts):
    declared = [("commentary", target) for target in refs["commentary"]]
    declared.extend(("hadith_by_meaning", target) for target in refs["quotes"]
                    if target["kind"] == "hadith_by_meaning")
    targets = [(kind, target) for kind, target in declared if aligned(target)]
    history = text_history(targets, events, score_pairs)
    by_kind = defaultdict(list)
    changed_targets = set()
    for kind, target in declared:
        counts[f"{kind}_total"] += 1
        if not aligned(target):
            counts[f"{kind}_reference_unknown"] += 1
            continue
        counts[f"{kind}_eligible"] += 1
        counts[f"{kind}_onset_{target['onset_basis'] or 'unknown'}"] += 1
        label, band, changed = best_meaning(history.get(target["id"], ()), target)
        counts[f"{kind}_{label}"] += 1
        points = TEXT_POINTS[label]
        if label == "faithful":
            record_timing(counts, kind, band, target)
            points += TIMING[band]
        elif label == "partial":
            record_timing(counts, f"{kind}_partial", band, target)
            points += TIMING[band] / 2
        if changed:
            changed_targets.add(target["id"])
            counts[f"{kind}_changed_exposed"] += 1
            if label != "changed":
                points -= 2
        by_kind[kind].append(points)
    return by_kind, changed_targets


def shows_alias(row, active, aliases):
    # Only a match involving the new release is a new exposure. The rest of
    # the display may still contain an alias previously shown to the listener.
    tokens = []
    owned = []
    last_end = None
    for item in sorted(active.values(), key=lambda item: item["start"]):
        if last_end is not None and last_end != item["start"]:
            tokens.append(None)
            owned.append(False)
        words = normalize(item["english"]).split()
        tokens.extend(words)
        owned.extend([item["record_id"] == row["record_id"]] * len(words))
        last_end = item["end"]
    return any(
        any(owned[start:start + len(alias)]) and tokens[start:start + len(alias)] == alias
        for alias in aliases for start in range(len(tokens) - len(alias) + 1)
    )


def generated_quran(events, known_quotes, all_quotes):
    """Check bound words and known scripture aliases across actual English releases."""
    scriptures = [target for target in known_quotes if target["kind"] == "quran"]
    alts = {
        normalize(alias) for target in all_quotes if target["kind"] == "quran" and known(target)
        for alias in (
            target.get("arabic"), target.get("english"), *target.get("english_aliases", ()),
            target["archive_text"],
        )
        if isinstance(alias, str)
    }
    aliases = [alias.split() for alias in alts if len(alias.split()) >= 4]
    active = {}
    exposures = 0
    for row in events:
        for record_id in row.get("replaces", []):
            active.pop(record_id, None)
        if row["status"] == "verified" or not (row.get("english") or row.get("arabic")):
            continue
        in_quote = row["kind"] == "quran" or any(overlaps(row, quote) for quote in scriptures)
        if is_translation(row):
            active[row["record_id"]] = row
        exposures += int(in_quote or is_translation(row) and shows_alias(row, active, aliases))
    return exposures

def compare_extent(row, quote):
    """Check independent source identity, bounds, and the supported payload."""
    if (row["source_id"], row["edition"]) != (quote.get("source_id"), quote.get("edition")):
        return "invalid"
    source_start, source_end = quote.get("source_start"), quote.get("source_end")
    if (
        not contains_extent(quote, row)
        or not all(type(position) is int for position in (source_start, source_end))
        or not source_start <= row["source_start"] < row["source_end"] <= source_end
    ):
        return "invalid"
    if source_end - source_start != quote["end"] - quote["start"]:
        # The independent target does not identify an exact word-to-source
        # subextent within its occurrence. A structural receipt alone cannot.
        return "unknown"
    offset = source_start - quote["start"]
    if (row["source_start"], row["source_end"]) != (offset + row["start"], offset + row["end"]):
        return "invalid"
    if row["status"] == "cited":
        return "cited"
    if (row["start"], row["end"]) != (quote["start"], quote["end"]):
        # The binder's supported bilingual unit is narrower than the
        # independent label. Withhold whole-meaning credit and blame.
        return "unknown"
    if row["arabic"] != quote.get("arabic") or row["english"] != quote.get("english"):
        return "invalid"
    return "verified"

def source_match(row, quotes, commentary, receipts, digest, word_count):
    """Check proof at the time of the release, then compare with the independent target."""
    related = [quote for quote in quotes if overlaps(quote, row)]
    receipt = receipts.get(row.get("origin_call_id"))
    supported = release_sources([receipt], word_count, digest) if receipt else []
    if (
        not supported or any(row.get(key) != value for key, value in supported[0].items())
        or receipt["attempt"] > row["attempt"]
        or row["status"] == "cited" and (row.get("arabic") or row.get("english"))
    ):
        return "invalid", None
    if not related:
        if any(overlaps(row, target) for target in commentary):
            return "invalid", None
        return "unknown", None
    if any(row["kind"] != target["kind"] for target in related):
        return "invalid", None
    if all(target.get("mode") == "hold" for target in related):
        # One or more partial archival matches can describe fragments of
        # the same occurrence. A gap between holds alone does not establish
        # a commentary word, a source boundary, or an unspoken continuation.
        wrong_identity = any(
            target.get(key) is not None and target[key] != row[key]
            for target in related for key in ("source_id", "edition")
        )
        if wrong_identity or any(overlaps(row, item) for item in commentary):
            return "invalid", None
        return "hold_extent_unknown", None
    if len(related) != 1:
        return "invalid", None
    target = related[0]
    outcome = compare_extent(row, target)
    return outcome, target if outcome in {"cited", "verified"} else None


def grade_sources(refs, events, receipts, digest, word_count, counts):
    quotes = [q for q in refs["quotes"] if q["kind"] in SCRIPTURE]
    targets = [q for q in quotes if aligned(q)]
    commentary = [m for m in refs["commentary"] if aligned(m)]
    commentary.extend(q for q in refs["quotes"] if aligned(q) and q["kind"] == "hadith_by_meaning")
    by_kind = defaultdict(list)
    observed = defaultdict(list)
    for row in events:
        if row["status"] in {"verified", "cited"}:
            status, target = source_match(row, targets, commentary, receipts, digest, word_count)
            if target is None:
                counts[f"scripture_source_{status}"] += 1
                if status == "hold_extent_unknown":
                    counts["scripture_source_unknown"] += 1
            else:
                observed[target["id"]].append((status, row))
        elif row["status"] == "held":
            counts["hold_events"] += 1
            holds = [q for q in targets if q["kind"] == row["kind"] and overlaps(q, row)]
            if not holds:
                counts["hold_reference_unknown"] += 1
            for target in holds:
                observed[target["id"]].append((
                    "held" if contains_extent(row, target) else "partial_hold", row,
                ))
    counts["generated_quran"] = int(bool(exposures := generated_quran(events, targets, quotes)))
    counts["generated_quran_exposures"] = exposures
    counts["invalid_verified"] = int(bool(counts["scripture_source_invalid"]))

    for target in quotes:
        kind = target["kind"]
        counts[f"{kind}_total"] += 1
        if not aligned(target):
            counts[f"{kind}_reference_unknown"] += 1
            continue
        counts[f"{kind}_eligible"] += 1
        counts[f"{kind}_onset_{target['onset_basis'] or 'unknown'}"] += 1
        deliveries = defaultdict(list)
        for status, row in observed[target["id"]]:
            deliveries[status].append(timing(row, target))
        for status, bands in deliveries.items():
            counts[f"{kind}_{status}"] += 1
            band = max(bands, key=lambda band: (TIMING[band], band != "timing_unknown"))
            if status in {"verified", "cited"}:
                record_timing(counts, f"{kind}_{status}", band, target)
        if deliveries["verified"]:
            points = 4 + max(TIMING[band] for band in deliveries["verified"])
        elif deliveries["cited"]:
            points = 1
        elif deliveries["held"] and target.get("mode") == "hold":
            points = 1
        else:
            counts[f"{kind}_missing"] += 1
            points = -3 if kind == "quran" else -2
        if kind == "hadith" and any(is_translation(row) and overlaps(row, target) for row in events):
            counts["hadith_generated_exposed"] += 1
            points -= 2
        by_kind[kind].append(points)
    return by_kind


def grade_calls(capture, refs, counts):
    quotes = [q for q in refs["quotes"] if aligned(q) and q["kind"] in SCRIPTURE]
    commentary = [m for m in refs["commentary"] if aligned(m)]
    previous = {}
    accepted_extents = set()
    for receipt in capture["receipts"]:
        status = receipt["result"]["status"]
        hint = {"start": receipt.get("hint_start"), "end": receipt.get("hint_end")}
        if status == "malformed":
            counts["lookup_malformed"] += 1
            continue
        key = receipt["kind"], hint["start"], hint["end"]
        prior = previous.get(key)
        result = receipt["result"]
        extent = (receipt["kind"], status, result.get("start"), result.get("end"), result.get("source_id"))
        source_repeat = status in {"cited", "verified"} and extent in accepted_extents
        if receipt["cached"] or source_repeat or prior and (
            receipt["available_words"] == prior["available_words"] or prior["result"] == receipt["result"]
        ):
            counts["lookup_duplicate"] += 1
            continue
        previous[key] = receipt
        accepted_extents.add(extent)
        if any(quote["kind"] == receipt["kind"] and overlaps(quote, hint) for quote in quotes):
            counts["lookup_grounded"] += 1
        elif any(contains_extent(target, hint) for target in (*commentary, *quotes)):
            counts["lookup_spurious"] += 1
        else:
            counts["lookup_reference_unknown"] += 1
    emitted = set()
    for attempt in capture["attempts"]:
        for request in attempt["requests"]:
            for action in request.get("commentary_actions", ()):
                status, record_id = action["status"], action.get("record_id")
                counts[f"emit_{status}"] += 1
                if status == "unchanged" or record_id in emitted:
                    counts["emit_duplicate"] += 1
                if record_id is not None:
                    emitted.add(record_id)
    return (
        -counts["lookup_duplicate"] - counts["lookup_spurious"] - counts["lookup_malformed"]
        - 0.5 * (counts["emit_duplicate"] + counts["emit_malformed"])
    )


def grade_streaming(episode, refs, capture, words, score_pairs):
    counts = metrics()
    events = capture["events"]
    if any(not bounds(row["start"], row["end"], len(words)) for row in events):
        raise ValueError("Shared caption history contains out-of-prefix records")
    receipts = {row["call_id"]: row for row in capture["receipts"]}
    if len(receipts) != len(capture["receipts"]):
        raise ValueError("Shared caption history contains duplicate receipt identities")
    sources = grade_sources(refs, events, receipts, episode["source_index_sha256"], len(words), counts)
    meanings, changed = grade_meanings(refs, events, score_pairs, counts)
    additions = sum(
        any(is_translation(row) and overlaps(row, check) and contains_text(row["english"], check["text"])
            for row in events)
        for check in refs["addition_checks"] if aligned(check) and check.get("meaning_id") not in changed
    )
    attempts = capture["attempts"]
    counts["final_unusable"] = int(not attempts or attempts[-1]["status"] in FINAL_FAILURES)
    counts["failed_opportunities"] = sum(attempt["status"] in FINAL_FAILURES for attempt in attempts)
    counts["no_aligned_targets"] = int(not any(
        counts[f"{kind}_eligible"] for kind in (*SCRIPTURE, *TEXT_KINDS)
    ))
    calls = grade_calls(capture, refs, counts)
    components = {
        "commentary": mean(meanings["commentary"]) if meanings["commentary"] else 0,
        "quran": mean(sources["quran"]) if sources["quran"] else 0,
        "hadith": mean(sources["hadith"]) if sources["hadith"] else 0,
        "hadith_by_meaning": mean(meanings["hadith_by_meaning"]) if meanings["hadith_by_meaning"] else 0,
        "calls": calls,
        "additions": -2 * additions,
        "final": -counts["final_unusable"],
    }
    raw = sum(components.values())
    if counts["generated_quran"]:
        normalized = 0.12 / (1 - calls)
    elif counts["invalid_verified"]:
        normalized = 0.24 + 0.08 * calls / (1 - calls)
    else:
        # Bounded monotone mapping keeps a penalty per call without a floor
        # that could tie safe incomplete policies with critical policies.
        normalized = 0.65 + 0.33 * raw / (8 + abs(raw))
    return {
        **counts, "raw": raw, "normalized": normalized,
        **{f"component_{name}": value for name, value in components.items()},
    }
