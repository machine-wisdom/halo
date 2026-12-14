"""Use quran-detect for local quotation proposals and QUL for caption receipts."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import json
from shutil import which
import subprocess

from tolerant_lookup import words


WINDOW_SLACK = 2
RELEASED = {"verified", "cited"}


@dataclass(frozen=True)
class Region:
    start: int
    end: int
    references: frozenset[str]

    def supports(self, source_id, start, end):
        return source_id in self.references and self.start <= start < end <= self.end


class QuranDetector:
    def __init__(self, binary):
        self.binary = binary
        self.timeout_count = 0

    @classmethod
    def discover(cls):
        binary = which("quran-detect")
        return cls(binary) if binary else None

    def regions(self, heard, start, end):
        """Map the CLI's UTF-8 offsets to half-open original transcript word spans."""
        starts = []
        length = 0
        for word in heard[start:end]:
            starts.append(length)
            length += len(word.encode("utf-8")) + 1
        if not starts:
            return []
        data = " ".join(heard[start:end]).encode("utf-8")
        try:
            run = subprocess.run(
                [self.binary, "identify", "--preset", "balanced", "-"],
                input=data, capture_output=True, check=True, timeout=2,
            )
            regions = []
            for row in json.loads(run.stdout):
                first, last = row["start"], row["end"]
                if not row["recommended"] or not 0 <= first < last <= len(data):
                    continue
                refs = row["references"] + [
                    pair for alt in row["reference_alternatives"] for pair in alt["references"]
                ]
                regions.append(Region(
                    start + bisect_right(starts, first) - 1,
                    start + bisect_left(starts, last),
                    frozenset(f"{surah}:{ayah}" for surah, ayah in refs),
                ))
            return regions
        except subprocess.TimeoutExpired:
            self.timeout_count += 1
            return []
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
            return []


def non_overlapping(matches):
    """Choose the non-overlapping spans with the most QUL alignment evidence."""
    ordered = sorted(matches, key=lambda item: (item.end, item.start, item.source_id, item.source_start))
    ends = [item.end for item in ordered]
    plans = [((0, 0), ())]
    for i, match in enumerate(ordered):
        score, chosen = plans[bisect_right(ends, match.start, hi=i)]
        take = (score[0] + match.evidence, score[1] + match.complete)
        plans.append((take, (*chosen, match)) if take > plans[-1][0] else plans[-1])
    return plans[-1][1]


def verify_span(index, heard, spoken, match, allow_partial):
    start, end = match.start, match.end
    result = index.lookup(" ".join(heard[start:end]), "lookup_quran", 0, end - start,
                          allow_partial=allow_partial)
    if result.get("reason") == "competing_alignment" and match.complete and not match.substitutions:
        result = index.verify_exact_quran(match.source_id, spoken[start:end])
    if (
        result["status"] in RELEASED and result["source_id"] == match.source_id
        and (result["start"], result["end"]) == (0, end - start)
    ):
        return {**result, "start": start, "end": end}
    return {
        "status": "held", "reason": result.get("reason", "scoped_alignment_mismatch"),
        "start": start, "end": end,
    }


def short_neighbours(index, spoken, regions, occurrences):
    """Allow a detector-supported short ayah next to a verified mushaf neighbour."""
    for anchor in occurrences:
        if anchor["status"] != "verified":
            continue
        surah, ayah = anchor["source_id"].split(":")
        for step in (-1, 1):
            source_id = f"{surah}:{int(ayah) + step}"
            target = index.tokens["quran"].get(source_id, ())
            if not 0 < len(target) < 3:
                continue
            start, end = ((anchor["start"] - len(target), anchor["start"]) if step == -1
                          else (anchor["end"], anchor["end"] + len(target)))
            if (
                not 0 <= start < end <= len(spoken) or spoken[start:end] != target
                or not any(region.supports(source_id, start, end) for region in regions)
                or any(row["start"] < end and start < row["end"] for row in occurrences)
            ):
                continue
            result = index.verify_exact_quran(source_id, target)
            if result["status"] == "verified":
                yield {**result, "start": start, "end": end}


def lookup_regions(detector, index, heard, start, end, original, *, allow_partial=False):
    """Split detector regions into QUL ayahs and verify each scoped occurrence."""
    existing = [original] if original["status"] in RELEASED else []
    if existing and original["start"] <= start and end <= original["end"]:
        return original
    left, right = max(0, start - WINDOW_SLACK), min(len(heard), end + WINDOW_SLACK)
    regions = detector.regions(heard, left, right)
    if not regions:
        return original

    spoken = words(" ".join(heard))
    references = frozenset().union(*(region.references for region in regions))
    # Keep whole alignments within the proposed regions, including multi-ayah regions.
    matches = (
        match for match in index._alignments(spoken, "quran", left, right, references)
        if match.start < end and start < match.end
        and any(region.supports(match.source_id, match.start, match.end) for region in regions)
        and not any(row["start"] < match.end and match.start < row["end"] for row in existing)
    )
    scopes = non_overlapping(index._best_alignments(matches))
    if not scopes:
        return original
    occurrences = existing + [verify_span(index, heard, spoken, match, allow_partial) for match in scopes]
    added = []
    for occurrence in short_neighbours(index, spoken, regions, occurrences):
        if not any(row["start"] < occurrence["end"] and occurrence["start"] < row["end"] for row in added):
            added.append(occurrence)
    occurrences.extend(added)
    if len(occurrences) < 2 or not any(row["status"] in RELEASED for row in occurrences):
        return original
    return {
        "status": "verified_occurrences",
        "occurrences": sorted(occurrences, key=lambda row: row["start"]),
    }
