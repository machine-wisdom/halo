"""Bind accepted native lookup results to caption records."""

from lookup import bounds, valid_heard_alignment
from passage_run import render


def overlaps(left, right):
    return left["start"] < right["end"] and right["start"] < left["end"]


def validate_source(trace, word_count):
    accepted = []
    for item in trace:
        result = item["result"]
        start, end = result.get("start"), result.get("end")
        if (
            item.get("call_id")
            and result.get("status") == "verified"
            and bounds(start, end, word_count)
            and item["start"] == start
            and item["end"] == end
            and all(result.get(key) for key in ("arabic", "english", "source_id", "edition"))
        ):
            accepted.append(item)
    return accepted


def _supersedes(new, old):
    """Prefer a complete verified verse over a citation, or stronger evidence of the same source."""
    if (new['kind'] == 'quran' and new['status'] == 'verified'
        and not new.get('identified_from_prefix')
        and new['source_start'] == 0 and new['source_end'] == new['source_length']
        and old['kind'] == 'hadith' and old['status'] == 'cited'):
        return True
    prefix_verse = old.get('identified_from_prefix') is True
    wording = old.get('verified_wording') is True
    if old['status'] != 'cited' and not (prefix_verse or wording):
        return False
    if prefix_verse and new['status'] != 'verified':
        return False
    return (
        (new['kind'], new['source_id'], new['edition'], new['source_length'])
        == (old['kind'], old['source_id'], old['edition'], old['source_length'])
        and new['source_start'] - new['start'] == old['source_start'] - old['start']
        and new['start'] <= old['start'] and old['end'] <= new['end']
        and ((new['start'], new['end']) != (old['start'], old['end'])
             or old['status'] == 'cited' and new['status'] == 'verified')
    )


def release_sources(trace, word_count, digest):
    """Select uncontested source releases with evidence from the original prefix."""
    if not digest:
        return []
    by_call = {}
    conflicts = set()
    for item in trace:
        call_id = item.get("call_id")
        if call_id and not item.get("cached") and by_call.setdefault(call_id, item) != item:
            conflicts.add(call_id)
    candidates = [item for call_id, item in by_call.items() if call_id not in conflicts]
    verified = {item["call_id"] for item in validate_source(candidates, word_count)}
    unique = {}
    for item in candidates:
        result = item["result"]
        status = result["status"]
        start, end = item["start"], item["end"]
        available = item.get("available_words")
        source_start, source_end = result.get("source_start"), result.get("source_end")
        source_length = result.get("source_length")
        source_id, edition = result.get("source_id"), result.get("edition")
        if (
            status not in {"cited", "verified"}
            or item.get("source_index_sha256") != digest or item["kind"] not in {"quran", "hadith"}
            or type(available) is not int or available > word_count or not bounds(start, end, available)
            or (start, end) != (result.get("start"), result.get("end"))
            or type(source_length) is not int or not bounds(source_start, source_end, source_length)
            or not valid_heard_alignment(result, item["kind"])
            or not all(isinstance(value, str) and value.strip() for value in (source_id, edition))
        ):
            continue
        complete = source_start == 0 and source_end == source_length
        identified = result.get('identified_from_prefix') is True and item['kind'] == 'quran'
        wording = (result.get('verified_wording') is True and item['kind'] == 'hadith' and not complete
                   and isinstance(result.get('arabic'), str) and result['arabic'].strip()
                   and result.get('english') == "")
        if status == "verified":
            if not wording and (not (complete or identified) or item["call_id"] not in verified or not all(
                isinstance(result[key], str) and result[key].strip() for key in ("arabic", "english")
            )):
                continue
        elif complete:
            continue

        record = {
            "kind": item["kind"], "start": start, "end": end, "status": status,
            "source_id": source_id, "edition": edition, "source_index_sha256": digest,
            "source_start": source_start, "source_end": source_end, "source_length": source_length,
        }
        if status == "verified":
            record.update(arabic=result["arabic"], english=result["english"])
            if identified:
                record["identified_from_prefix"] = True
            if wording:
                record["verified_wording"] = True
        # Preserve the first original receipt for identical caption evidence.
        alignment = result.get("word_alignment")
        key = (*record.values(), tuple(alignment) if alignment else None)
        if alignment:
            record["word_alignment"] = list(alignment)
        unique.setdefault(key, {**record, "origin_call_id": item["call_id"]})

    candidates = list(unique.values())
    return [
        record for record in candidates
        if not any(
            other is not record and overlaps(record, other) and not _supersedes(record, other)
            for other in candidates
        )
    ]


def matching_source(quote, accepted):
    candidates = [
        item for item in accepted
        if item["kind"] == quote["kind"] and overlaps(quote, item)
    ]
    exact_hints = [
        item for item in candidates
        if (item.get("hint_start"), item.get("hint_end")) == (quote["start"], quote["end"])
    ]
    if exact_hints:
        candidates = exact_hints
    unique = {(item["start"], item["end"], item["result"]["source_id"]) for item in candidates}
    return candidates[0] if len(unique) == 1 else None


def source_render(content, trace, word_count):
    """Use a model-proposed quote and an accepted source result to paint its heard words."""
    # Use no tool results in the base renderer. A matching interval alone does not establish
    # source provenance, and the binder must use the accepted call receipt.
    result = render(content, [], word_count, inclusive=True)
    if not result["complete"]:
        return {**result, "paintable": False}

    accepted = validate_source(trace, word_count)
    held = {
        (item["kind"], item["hint_start"], item["hint_end"]): item
        for item in trace
        if item.get("source_index_sha256") and item.get("call_id")
        and item["result"].get("status") == "held"
        and bounds(item.get("hint_start"), item.get("hint_end"), word_count)
    }
    bindings = []
    for proposal in result["captions"]:
        if proposal["kind"] in ("quran", "hadith"):
            match = matching_source(proposal, accepted)
            if match:
                bindings.append((proposal, match))

    conflicting = {
        proposal["start"] for proposal, bound in bindings
        if any(other is not proposal and overlaps(bound, other_bound)
               for other, other_bound in bindings)
    }
    replacements = {proposal["start"]: bound for proposal, bound in bindings
                    if proposal["start"] not in conflicting}
    selected = []
    withheld = []
    for proposal in result["captions"]:
        if proposal["start"] in replacements:
            match = replacements[proposal["start"]]
            selected.append({
                **proposal, **{key: match["result"][key]
                               for key in ("arabic", "english", "edition", "source_id")},
                "start": match["start"], "end": match["end"], "status": "verified",
                "origin_call_id": match["call_id"],
                "model_start": proposal["start"], "model_end": proposal["end"],
            })
            if "source_index_sha256" in match:
                selected[-1].update(
                    source_index_sha256=match["source_index_sha256"],
                    source_start=match["result"]["source_start"],
                    source_end=match["result"]["source_end"],
                )
        elif any(overlaps(proposal, bound) for bound in replacements.values()):
            withheld.append({"kind": proposal["kind"], "start": proposal["start"], "end": proposal["end"]})
        else:
            hold = held.get((proposal["kind"], proposal["start"], proposal["end"]))
            if hold:
                proposal = {
                    **proposal,
                    "status": "held",
                    "origin_call_id": hold["call_id"],
                    "source_index_sha256": hold["source_index_sha256"],
                }
            selected.append(proposal)
    selected.sort(key=lambda span: span["start"])
    contiguous = all(
        left["end"] == right["start"] for left, right in zip(selected, selected[1:])
    )
    complete = bool(selected) and contiguous and selected[0]["start"] == 0 and selected[-1]["end"] == word_count
    return {
        "complete": complete, "paintable": bool(selected), "captions": selected,
        "issues": [] if complete else ["coverage_gap_after_source_binding"],
        "withheld_overlapping_model_spans": withheld,
        "binding_conflicts": sorted(conflicting),
    }
