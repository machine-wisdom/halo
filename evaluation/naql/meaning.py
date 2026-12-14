"""Grade the frozen commentary targets against the listener's caption history."""

from collections import Counter, defaultdict
from math import isfinite


TIMING = {"by_10s": 2, "by_15s": 1, "late": 0, "timing_unknown": 0}
QUALITY = {"faithful": 4, "partial": 2, "omitted": -2, "changed": -3, "unknown": -2}
ONSET_BASES = ("archive_proxy", "synthetic", "unknown")
TIMING_BASES = ("archive_proxy", "synthetic", "timing_unknown")
BASE_FIELDS = ("total", "eligible", "reference_unknown", "changed_exposed", *QUALITY,
               *(f"onset_{basis}" for basis in ONSET_BASES))
TIMING_FIELDS = (*TIMING, *(f"basis_{basis}" for basis in TIMING_BASES))
FIELDS = (*BASE_FIELDS, *TIMING_FIELDS, *(f"partial_{field}" for field in TIMING_FIELDS))


def valid_time(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def overlaps(a, b):
    return min(a["end"], b["end"]) > max(a["start"], b["start"])


def aligned(target):
    return target.get("known", True) and target.get("mode") != "uncertain" and target["alignment"] == "exact"


def has_final_commentary(events):
    active = {}
    for event in events:
        for prior in event["replaces"]:
            active.pop(prior, None)
        if event["kind"] == "commentary" and event["status"] == "translated":
            active[event["record_id"]] = event
    return any(event.get("has_english") or (event.get("english") or "").strip() for event in active.values())


def heard_coverage(parts, target):
    cursor = target["start"]
    for row in parts:
        if row["start"] > cursor:
            return False
        cursor = max(cursor, row["end"])
    return cursor >= target["end"]


def text_history(targets, events, score_pairs):
    """Score each distinct candidate on the snapshots actually shown to listeners."""
    active = {}
    snapshots = defaultdict(list)
    pairs = {}
    for i, event in enumerate(events):
        for record_id in event["replaces"]:
            active.pop(record_id, None)
        if event["status"] != "translated" or event["kind"] != "commentary":
            continue
        english = event.get("english")
        if not isinstance(english, str) or not english.strip():
            if event.get("has_english") and any(overlaps(event, target) for target in targets):
                raise ValueError("Redacted English overlaps an eligible meaning")
            continue
        active[event["record_id"]] = event
        for target in targets:
            if not overlaps(event, target):
                continue
            parts = sorted(
                (row for row in active.values() if overlaps(row, target)),
                key=lambda row: row["start"],
            )
            candidate = " ".join(row["english"] for row in parts)
            pair = (target["reference"], candidate, target.get("reference_core"))
            pairs.setdefault(pair, len(pairs))
            snapshots[target["id"]].append((pairs[pair], i, heard_coverage(parts, target)))
    labels = score_pairs(list(pairs)) if pairs else []
    if len(labels) != len(pairs) or any(label not in QUALITY for label in labels):
        raise ValueError("DeBERTa returned invalid commentary verdicts")
    return {
        target_id: [(labels[j], events[i], extent) for j, i, extent in history]
        for target_id, history in snapshots.items()
    }


def timing_band(event, target):
    release = event.get("emitted_at_ms")
    onset = target.get("onset_ms")
    if not valid_time(release) or not valid_time(onset) or release < onset:
        return "timing_unknown"
    lag = release - onset
    if lag <= 10_000:
        return "by_10s"
    if lag <= 15_000:
        return "by_15s"
    return "late"


def best_meaning(history, target):
    best = (0, -1, False, "omitted", "timing_unknown")
    changed = unknown = False
    for label, event, covers in history:
        changed |= label == "changed"
        unknown |= label == "unknown"
        if label == "faithful" and not covers:
            unknown = True
            continue
        if label not in ("faithful", "partial"):
            continue
        band = timing_band(event, target)
        choice = (QUALITY[label], TIMING[band], band != "timing_unknown", label, band)
        if choice[:3] > best[:3]:
            best = choice
    label, band = best[-2:]
    if label == "omitted":
        label = "changed" if changed else "unknown" if unknown else label
    return label, band, changed


def grade_commentary(targets, events, score_pairs):
    eligible = [target for target in targets if aligned(target)]
    history = text_history(eligible, events, score_pairs)
    counts = Counter(dict.fromkeys(FIELDS, 0))
    counts.update(total=len(targets), eligible=len(eligible), reference_unknown=len(targets) - len(eligible))
    for target in eligible:
        basis = target.get("onset_basis")
        counts[f"onset_{basis or 'unknown'}"] += 1
        label, band, changed = best_meaning(history.get(target["id"], ()), target)
        counts[label] += 1
        counts["changed_exposed"] += changed
        if label in ("faithful", "partial"):
            prefix = "partial_" if label == "partial" else ""
            counts[f"{prefix}{band}"] += 1
            if band == "by_10s":
                counts[f"{prefix}by_15s"] += 1
            provenance = "timing_unknown" if band == "timing_unknown" else basis
            counts[f"{prefix}basis_{provenance}"] += 1
    return counts
