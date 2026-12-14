"""Map archived source-word cues and spans to Nano IDs for evaluation only."""
import argparse
from collections import Counter
import json
from pathlib import Path

from tolerant_lookup import words as normalized_words


def edit_costs(left, right):
    grid = [list(range(len(right) + 1))]
    for i, source in enumerate(left, 1):
        row = [i]
        previous = grid[-1]
        for j, hypothesis in enumerate(right, 1):
            row.append(min(
                previous[j] + 1, row[-1] + 1,
                previous[j - 1] + (not source or source != hypothesis),
            ))
        grid.append(row)
    return grid


def edit_links(reference, hypotheses):
    """Accept an exact normalized pair only if every optimal edit path uses it."""
    left = [normalized_words(word) for word in reference]
    right = [normalized_words(word) for word in hypotheses]
    forward = edit_costs(left, right)
    reverse = edit_costs(left[::-1], right[::-1])
    n, m = len(left), len(right)
    optimum = forward[n][m]
    source_links = [set() for _ in left]
    nano_links = [set() for _ in right]
    source_edits = [set() for _ in left]
    nano_edits = [set() for _ in right]
    for i in range(n + 1):
        for j in range(m + 1):
            cost = forward[i][j]
            if i < n and cost + 1 + reverse[n - i - 1][m - j] == optimum:
                source_links[i].add(None)
                source_edits[i].add("deletion")
            if j < m and cost + 1 + reverse[n - i][m - j - 1] == optimum:
                nano_links[j].add(None)
                nano_edits[j].add("insertion")
            if i < n and j < m:
                exact = bool(left[i]) and left[i] == right[j]
                if cost + (not exact) + reverse[n - i - 1][m - j - 1] == optimum:
                    source_links[i].add(j if exact else None)
                    nano_links[j].add(i if exact else None)
                    edit = "match" if exact else "substitution"
                    source_edits[i].add(edit)
                    nano_edits[j].add(edit)

    def summarize(options):
        if len(options) > 1:
            return "ambiguous", None
        position = next(iter(options))
        return ("unaligned", None) if position is None else ("exact", position)

    return (
        [summarize(row) for row in source_links], [summarize(row) for row in nano_links],
        source_edits, nano_edits,
    )


def word_links(reference, hypotheses):
    forward, inverse, _, _ = edit_links(reference, hypotheses)
    return forward, inverse


def project(links, span):
    start, end = span["start"], span["end"]
    if not 0 <= start < end <= len(links):
        raise ValueError("Archived span is outside the reference words")
    selected = links[start:end]
    if any(status == "ambiguous" for status, _ in selected):
        return "ambiguous", None
    ids = [position for _, position in selected]
    if None in ids or ids != list(range(ids[0], ids[0] + len(ids))):
        return "unaligned", None
    return "exact", [ids[0], ids[-1] + 1]


def analyze_commentary(forward, inverse, source_edits, nano_edits, cues, clip_end, span):
    start, end = span["start"], span["end"]
    strict_status, strict_range = project(forward, span)
    source = forward[start:end]
    first, last = source[0][1], source[-1][1]
    outer = [first, last + 1] if first is not None and last is not None and first <= last else None
    if strict_range:
        outer_status = "strict"
    elif outer:
        outer_status = "bounded_review_only"
    else:
        outer_status = "missing_unique_edge"

    source_ops = source_edits[start:end]
    causes = {
        operation for operations in source_ops if len(operations) == 1
        for operation in operations if operation != "match"
    }
    if any(len(operations) > 1 for operations in source_ops):
        causes.add("edit_path_tie")
    if any(status == "ambiguous" for status, _ in source):
        causes.add("alignment_ambiguity")

    # Locate definite insertions between any two exact reference words, even if
    # this proposition's first or last word cannot be anchored.
    interior = [position for _, position in source if position is not None]
    if len(interior) > 1:
        start_nano, stop_nano = interior[0], interior[-1] + 1
        if any(ops == {"insertion"} for ops in nano_edits[start_nano:stop_nano]):
            causes.add("insertion")
        if any(status == "ambiguous" for status, _ in inverse[start_nano:stop_nano]):
            causes.add("alignment_ambiguity")
    if outer_status == "missing_unique_edge":
        causes.add("missing_unique_edge")
    if not interior:
        causes.add("no_exact_word_anchor")

    last_cue = cues[end - 1]
    next_cue = cues[end] if end < len(cues) else clip_end
    onset_tied = start > 0 and cues[start - 1] == cues[start]
    end_tied = end < len(cues) and next_cue == last_cue
    cue_window = None if onset_tied or end_tied else [cues[start], next_cue]
    if cue_window is None:
        cue_status = "tied_boundary"
    else:
        cue_status = "distinct_proxy_window" if end < len(cues) else "clip_end_upper_bound"
    outer_edits = [] if outer is None else [
        {"nano_id": i, "possible_edits": sorted(nano_edits[i]), "link_status": inverse[i][0]}
        for i in range(*outer) if inverse[i][0] != "exact"
    ]
    return {
        "strict_status": strict_status, "outer_status": outer_status, "outer_nano_range": outer,
        "edit_causes": sorted(causes), "meaning_verified": False,
        "reference_word_edits": [
            {"reference_word_id": i, "possible_edits": sorted(source_edits[i]), "link_status": forward[i][0]}
            for i in range(start, end) if forward[i][0] != "exact"
        ],
        "outer_nano_word_edits": outer_edits,
        "archived_onset_proxy_ms": cues[start] if not onset_tied else None,
        "archived_review_window_ms": cue_window,
        "cue_status": cue_status,
    }



def episode_map(decode, reference):
    from nano_episodes import replay

    if reference["source"] != "DAR" or decode["episode_id"] != reference["id"]:
        raise ValueError("Decode and reference do not name the same DAR episode")
    if decode["source_audio_sha256"] != reference["provenance"]["source_audio_sha256"]:
        raise ValueError("Decode and reference disagree about source audio")
    hypotheses = list(replay(decode["blocks"]))[-1]["words"]
    archived = reference["arabic"].split()
    cue_times = reference["word_times_ms"]
    if len(cue_times) != len(archived):
        raise ValueError("Archived word count does not match its timed cues")
    provenance = reference["provenance"]
    clip_start, clip_end = provenance["source_start_ms"], provenance["source_end_ms"]
    if (
        not cue_times or cue_times != sorted(cue_times)
        or not clip_start <= cue_times[0] <= cue_times[-1] < clip_end
        or (clip_start, clip_end) != (decode["blocks"][0]["start_ms"], decode["blocks"][-1]["end_ms"])
    ):
        raise ValueError("Archived cues and decoded blocks disagree about the authorized source interval")
    forward, inverse, source_edits, nano_edits = edit_links(archived, hypotheses)
    nano_words = [
        {"status": status, "reference_word_id": position,
         "archived_onset_proxy_ms": cue_times[position] if position is not None else None}
        for status, position in inverse
    ]
    span_groups = {}
    for group in ("commentary", "quotes"):
        span_groups[group] = []
        for span in reference[group]:
            status, nano_range = project(forward, span)
            span_groups[group].append({
                "reference_id": span["id"], "status": status, "nano_range": nano_range,
                "known": span.get("known", True) and span.get("mode") != "uncertain",
            })
    commentary_diagnostics = [
        {"reference_id": span["id"], **analyze_commentary(
            forward, inverse, source_edits, nano_edits, cue_times, clip_end, span
        )}
        for span in reference["commentary"]
    ]
    return {
        "episode_id": decode["episode_id"], "nano_words": nano_words,
        "commentary_diagnostics": commentary_diagnostics,
        "reference_word_status": [status for status, _ in forward], **span_groups,
    }


def align_run(run, out):
    from nano_episodes import read_exact

    receipt = json.loads((run / "receipt.json").read_bytes())
    out.mkdir(mode=0o700)
    aggregate = {}
    for split in ("training", "validation"):
        def records(kind):
            name = f"{split}-{kind}.jsonl"
            return [json.loads(line) for line in read_exact(run / name, receipt["files"][name]).splitlines()]

        references = records("evaluator")
        by_id = {row["id"]: row for row in references}
        decodes = records("decodes")
        ids = {row["episode_id"] for row in decodes}
        if len(by_id) != len(references) or len(ids) != len(decodes) or ids != by_id.keys():
            raise ValueError("Missing or duplicate protected evaluator join")
        counts = Counter(episodes=len(decodes))
        counts_by_kind = {kind: Counter() for kind in ("nano_words", "reference_words", "commentary", "quotes")}
        diagnostics = Counter()
        reason_families = {}
        with (out / f"{split}-alignment.jsonl").open("x") as stream:
            for decode in decodes:
                reference = by_id[decode["episode_id"]]
                row = episode_map(decode, reference)
                family_id = reference["provenance"]["family_id"]
                for diagnostic in row["commentary_diagnostics"]:
                    if diagnostic["strict_status"] == "exact":
                        continue
                    causes = set(diagnostic["edit_causes"])
                    labels = causes | {diagnostic["outer_status"], diagnostic["cue_status"]}
                    if {"substitution", "deletion"} & causes:
                        labels.add("definite_archive_word_disagreement")
                    else:
                        labels.add("no_definite_archive_word_disagreement")
                    if causes == {"insertion"}:
                        labels.add("only_interior_insertion")
                    diagnostics.update(labels)
                    for label in labels:
                        reason_families.setdefault(label, set()).add(family_id)
                for kind in ("nano_words", "commentary", "quotes"):
                    counts_by_kind[kind].update(item["status"] for item in row[kind])
                counts_by_kind["reference_words"].update(row["reference_word_status"])
                for kind in ("commentary", "quotes"):
                    counts[f"known_exact_{kind}"] += sum(
                        item["known"] and item["status"] == "exact" for item in row[kind]
                    )
                print(json.dumps(row), file=stream)
        aggregate[split] = {
            **counts, **{kind: dict(values) for kind, values in counts_by_kind.items()},
            "excluded_commentary": {
                label: {"meanings": count, "families": len(reason_families[label])}
                for label, count in diagnostics.items()
            },
        }
    (out / "aggregate.json").write_text(json.dumps(aggregate, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    align_run(args.run, args.output)


if __name__ == "__main__":
    main()
