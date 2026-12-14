"""Conservative local alignment from approximate transcript word hints."""

import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
from itertools import pairwise
from pathlib import Path

from index_sources import tanzil_verses as numbered_verses
from lookup import bounds, normalize

EDGE_RADIUS = 6
START_HINT_WORDS = 40
MAX_HINT_WORDS = 120
RUNNER_UP_MARGIN = 2
QUL_CANDIDATE_SHA256 = (
    "f65fdcc26de33b8147383c9d4e48374dc66a792506fb9a300e3457039cd2d032"
)
DIAGNOSTIC_TANZIL_SHA256 = (
    "228df2a717671aeb9d2ff573002bd28d6b3f973f4bc7153554e3a81663d67610"
)
HADITH_SIZE = 33_906
HAMZA = str.maketrans("ؤئ", "ءء")


@dataclass(frozen=True)
class Policy:
    anchor: int
    substitution_min_words: int


POLICIES = {"quran": Policy(3, 6), "hadith": Policy(4, 10)}


@dataclass(frozen=True)
class Match:
    source_id: str
    start: int
    end: int
    source_start: int
    source_end: int
    source_length: int
    substitutions: int

    @property
    def complete(self):
        return self.source_start == 0 and self.source_end == self.source_length

    @property
    def evidence(self):
        return self.end - self.start - 3 * self.substitutions


def words(text):
    return tuple(
        normalize(word.translate(HAMZA)).replace(" ", "") for word in text.split()
    )


def lexical_words(text):
    return tuple(filter(None, words(text)))


BASMALA = words("بسم الله الرحمن الرحيم")
FORMULAS = (BASMALA, *map(words, (
    "الحمد لله", "الحمد لله رب العالمين",
    "سبحان الله", "لا إله إلا الله", "الله أكبر", "أعوذ بالله من الشيطان الرجيم",
    "صلى الله عليه", "صلى الله عليه وسلم", "صلى الله عليه وآله وسلم", "عليه السلام",
    "رسول الله صلى الله عليه وسلم", "والسلام على رسول الله", "والصلاة والسلام على رسول الله",
    "رضي الله عنه", "رضي الله عنها",
)))


def formula_positions(tokens):
    return {i for start in range(len(tokens)) for formula in FORMULAS
            if tokens[start:start+len(formula)] == formula for i in range(start, start+len(formula))}


def formula_only(tokens):
    return bool(tokens) and len(formula_positions(tokens)) == len(tokens)


def sqlite_records(path):
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        return [
            dict(record)
            for record in conn.execute(
                "SELECT kind, source_id, arabic, english, edition, match_arabic FROM scripture"
            )
        ]


def exact_runs(target, spoken, shift, left, right, policy):
    """Yield exact runs and neighboring runs separated by one internal mismatch."""
    runs = []
    source = max(0, left - shift)
    stop = min(len(target), right - shift)
    while source < stop:
        if target[source] != spoken[shift + source]:
            source += 1
            continue
        start = source
        while source < stop and target[source] == spoken[shift + source]:
            source += 1
        runs.append((start, source))
        if source - start >= policy.anchor:
            yield start, source, 0

    for (start, end), (after, stop) in pairwise(runs):
        if after == end + 1 and stop - start >= policy.substitution_min_words:
            yield start, stop, 1


class TolerantScriptureIndex:
    """Use full candidate inventories to decide, and bilingual records to render."""

    def __init__(self, records, canonical_quran, hadith_candidates, *, keep_hadith_punctuation=False):
        payload_counts = Counter((row["kind"], row["source_id"]) for row in records)
        self.payloads = {
            key: row
            for row in records
            if payload_counts[key := (row["kind"], row["source_id"])] == 1
        }
        # LK-only offline evaluations omit Qur'an entirely.
        quran = {key: words(text) for key, text in canonical_quran or ()}
        if canonical_quran is not None and len(quran) != 6236:
            raise ValueError(
                "Tolerant Qur'an lookup requires all 6,236 source candidates"
            )
        self.tokens = {
            "quran": quran,
            "hadith": self._hadith_inventory(hadith_candidates),
        }
        self.quran_exact_ids = defaultdict(list)
        for source_id, tokens in quran.items():
            self.quran_exact_ids[tokens].append(source_id)
        self.seeds = {
            kind: self._build_seeds(self.tokens[kind], policy.anchor)
            for kind, policy in POLICIES.items()
        }
        self._hadith_lexical = {} if keep_hadith_punctuation else {
            key: tuple(filter(None, tokens))
            for key, tokens in self.tokens["hadith"].items() if "" in tokens
        }
        self._hadith_lexical_seeds = self._build_lexical_hadith_seeds()

    @cached_property
    def quran_aligner(self):
        from quran_fuzzy import QuranAligner

        return QuranAligner(self.tokens['quran'])

    @cached_property
    def hadith_aligner(self):
        """The Qur'an's error-tolerant aligner over narrations, on lexical Matn words (publisher punctuation left out)."""
        from error_tolerant_hadith import HadithAligner

        return HadithAligner({
            key: self._hadith_lexical.get(key, tokens) for key, tokens in self.tokens['hadith'].items()
        })

    @staticmethod
    def _hadith_inventory(rows):
        hadith = [row for row in rows if row["kind"] == "hadith"]
        if len(hadith) != HADITH_SIZE:
            return {}
        counts = Counter(row["source_id"] for row in hadith)
        candidates = {}
        for ordinal, row in enumerate(hadith):
            source_id = row["source_id"]
            # Preserve every competing variant without allowing duplicate IDs to render.
            key = source_id if counts[source_id] == 1 else f"{source_id}#row{ordinal}"
            candidates[key] = words(row["match_arabic"] or row["arabic"])
        return candidates

    @classmethod
    def from_sqlite(
        cls,
        sqlite_path,
        quran_candidates_path,
        lk_candidates_path=None,
        *,
        diagnostic_tanzil=False,
    ):
        candidate_path = Path(quran_candidates_path)
        expected = (
            DIAGNOSTIC_TANZIL_SHA256 if diagnostic_tanzil else QUL_CANDIDATE_SHA256
        )
        if sha256(candidate_path.read_bytes()).hexdigest() != expected:
            raise ValueError(
                "Candidate file digest does not match the selected frozen source inventory"
            )
        records = sqlite_records(sqlite_path)
        hadith = (
            records
            if lk_candidates_path is None
            else sqlite_records(lk_candidates_path)
        )
        return cls(records, numbered_verses(candidate_path), hadith)

    @staticmethod
    def _build_seeds(corpus, size):
        seeds = defaultdict(list)
        for source_id, tokens in corpus.items():
            for offset in range(len(tokens) - size + 1):
                seed = tokens[offset : offset + size]
                if all(seed):
                    seeds[seed].append((source_id, offset))
        return seeds

    def _build_lexical_hadith_seeds(self):
        """Replace seed postings only for windows changed by publisher formatting."""
        width = POLICIES["hadith"].anchor
        original = self._build_seeds({key: self.tokens["hadith"][key] for key in self._hadith_lexical}, width)
        lexical = self._build_seeds(self._hadith_lexical, width)
        return {
            seed: [hit for hit in self.seeds["hadith"].get(seed, ()) if hit[0] not in self._hadith_lexical]
                  + lexical.get(seed, [])
            for seed in original.keys() | lexical.keys()
        }

    def _lexical_hadith_hits(self, seed):
        replacement = self._hadith_lexical_seeds.get(seed)
        return self.seeds["hadith"].get(seed, ()) if replacement is None else replacement

    def _rank(self, spoken, kind, start, end, *, candidates=None):
        left = max(0, start - EDGE_RADIUS)
        right = min(
            len(spoken),
            end + EDGE_RADIUS if end is not None else start + START_HINT_WORDS,
        )
        return self._best_alignments(
            match for match in self._alignments(spoken, kind, left, right, candidates)
            if abs(match.start - start) <= EDGE_RADIUS
            and (end is None or (abs(match.end - end) <= EDGE_RADIUS and start < match.end and match.start < end))
        )

    def _best_alignments(self, matches):
        """Keep one strongest alignment per source and transcript offset."""
        alignments = {}
        for match in matches:
            key = (match.source_id, match.start - match.source_start)
            prior = alignments.get(key)
            if prior is None or self._order(match) < self._order(prior):
                alignments[key] = match
        return sorted(alignments.values(), key=self._order)

    def _alignments(self, spoken, kind, left, right, candidates):
        policy = POLICIES[kind]
        # Keep the original layout for transcripts that already carry word IDs
        # for standalone punctuation. Otherwise align to lexical Matn words.
        lexical = kind == "hadith" and self._hadith_lexical and "" not in spoken[left:right]
        hits = self._lexical_hadith_hits if lexical else self.seeds[kind].get
        diagonals = {
            (source_id, offset - position)
            for offset in range(left, right - policy.anchor + 1)
            for source_id, position in (hits(spoken[offset : offset + policy.anchor]) or ())
            if candidates is None or source_id in candidates
        }
        for source_id, shift in diagonals:
            target = self.tokens[kind][source_id]
            if lexical:
                target = self._hadith_lexical.get(source_id, target)
            for first, last, substitutions in exact_runs(
                target, spoken, shift, left, right, policy
            ):
                yield Match(
                    source_id, shift + first, shift + last, first, last, len(target), substitutions
                )

    def verify_exact_quran(self, source_id, spoken):
        """Verify a scoped exact verse only when its whole wording identifies one ayah."""
        if self.quran_exact_ids.get(spoken) != [source_id]:
            return {"status": "held", "reason": "competing_alignment"}
        length = len(spoken)
        match = Match(source_id, 0, length, 0, length, length, 0)
        return self._resolve("quran", [match], allow_partial=False)

    @staticmethod
    def _order(match):
        return (
            -match.evidence,
            not match.complete,
            match.substitutions,
            match.start,
            match.end,
            match.source_id,
            match.source_start,
        )

    def lookup(self, arabic, name, start, end=None, *, allow_partial=False):
        spoken = words(arabic)
        kind = name.removeprefix("lookup_")
        if (
            name not in {"lookup_quran", "lookup_hadith"}
            or not bounds(start, len(spoken) if end is None else end, len(spoken))
            or (end is not None and end - start > MAX_HINT_WORDS)
        ):
            return {"status": "malformed"}
        if not self.tokens[kind]:
            return {"status": "unresolved", "reason": "candidate_inventory_incomplete"}

        return self._resolve(kind, self._rank(spoken, kind, start, end), allow_partial)

    def lookup_equivalent(self, arabic, name, start, end=None, *, allow_partial=False):
        """Bind equivalent exact wording while leaving the base matcher available for comparison."""
        spoken = words(arabic)
        limit = len(spoken) if end is None else end
        kind = name.removeprefix("lookup_")
        if (kind not in POLICIES or name != f"lookup_{kind}" or not bounds(start, limit, len(spoken))
                or (end is not None and end - start > MAX_HINT_WORDS)):
            return {"status": "malformed"}
        if not self.tokens[kind]:
            return {"status": "unresolved", "reason": "candidate_inventory_incomplete"}
        hint = spoken[start:limit]
        basmala_hint = kind == "quran" and end is not None and hint == BASMALA
        if formula_only(hint) and not basmala_hint:
            return {"status": "held", "reason": "formula_only"}
        ranked = self._rank(spoken, kind, start, end)
        original = self._resolve(kind, ranked, allow_partial)
        if kind == "quran" and original.get("reason") == "competing_alignment":
            best, *rivals = ranked
            # A complete, exact verse can resolve shared wording within its own span.
            # Competing whole verses and distinct heard extents still need disambiguation.
            if (best.complete and not best.substitutions and start <= best.start < best.end <= limit
                and all(not match.complete and best.start <= match.start < match.end <= best.end
                        for match in rivals if best.evidence - match.evidence < RUNNER_UP_MARGIN)):
                original = self._resolve(kind, [best], allow_partial)
        if original["status"] in {"verified", "cited"}:
            first, last = original["start"], original["end"]
            standalone_basmala = (basmala_hint and original["status"] == "verified"
                                  and original["source_id"] == "1:1" and (first, last) == (start, limit))
            if formula_only(spoken[first:last]) and not standalone_basmala:
                return {"status": "held", "reason": "formula_only"}
            return original
        if not allow_partial or original.get("reason") != "competing_alignment":
            return original
        # Use only exact candidates scoped to the requested words. A runner-up
        # on a different phrase elsewhere in the hint cannot establish equivalence.
        exact = [match for match in ranked if not match.substitutions and start <= match.start < match.end <= limit
                 and self.payloads.get((kind, match.source_id))]
        minimum = POLICIES[kind].anchor + (RUNNER_UP_MARGIN if kind == "quran" else 0)
        for match in exact:
            tokens = spoken[match.start:match.end]
            if match.evidence < minimum or formula_only(tokens):
                continue
            # A partial Hadith variant can omit a nearby lead-in or tail,
            # but cannot certify a materially displaced boundary or a chain
            # whose shared anchor is mostly an honorific.
            if kind == "hadith" and (
                match.start - start > 1 or limit - match.end > 2
                or len(tokens) - len(formula_positions(tokens)) < minimum
            ):
                continue
            alternatives = {other.source_id for other in exact if other.source_id != match.source_id
                            and min(match.end, other.end) - max(match.start, other.start) >= minimum}
            if not alternatives:
                continue
            if kind == "quran" or match.complete:
                return self._resolve(kind, [match], allow_partial=True)
            payload = self.payloads[kind, match.source_id]
            target = self.tokens[kind][match.source_id]
            text = (payload["match_arabic"] or payload["arabic"]).split()
            if match.source_length != len(target):
                target = self._hadith_lexical[match.source_id]
                text = [token for token in text if lexical_words(token)]
            if words(" ".join(text)) != target or not payload["edition"]:
                continue
            return {
                "status": "verified", "source_id": match.source_id, "edition": payload["edition"],
                "start": match.start, "end": match.end, "source_start": match.source_start,
                "source_end": match.source_end, "source_length": match.source_length,
                "arabic": " ".join(text[match.source_start:match.source_end]),
                "english": "", "verified_wording": True,
            }
        return original

    def _resolve(self, kind, ranked, allow_partial):
        """Apply the common ambiguity, extent and payload checks to aligned candidates."""
        if not ranked:
            return {"status": "unresolved", "reason": "no_candidate_cleared_alignment"}
        best, *others = ranked
        if others and best.evidence - others[0].evidence < RUNNER_UP_MARGIN:
            return {"status": "held", "reason": "competing_alignment"}

        extent = {
            "start": best.start,
            "end": best.end,
            "source_start": best.source_start,
            "source_end": best.source_end,
            "source_length": best.source_length,
            "substitutions": best.substitutions,
            "evidence": best.evidence,
            "runner_up_evidence": others[0].evidence if others else None,
        }
        if not best.complete and (
            not allow_partial or best.substitutions
            or best.evidence < POLICIES[kind].anchor + RUNNER_UP_MARGIN
        ):
            return {"status": "held", "reason": "partial_source_extent", **extent}

        payload = self.payloads.get((kind, best.source_id))
        if (
            not payload
            or not payload["english"]
            or not payload["arabic"]
            or not payload["edition"]
        ):
            return {
                "status": "unresolved",
                "reason": "verified_bilingual_payload_unavailable",
                **extent,
            }
        target = self.tokens[kind][best.source_id]
        payload_text = payload["match_arabic"] or payload["arabic"]
        payload_words = words(payload_text)
        if best.source_length != len(target):
            target = self._hadith_lexical[best.source_id]
            payload_words = tuple(filter(None, payload_words))
        if payload_words != target:
            return {
                "status": "unresolved",
                "reason": "bilingual_payload_extent_mismatch",
                **extent,
            }
        if not best.complete:
            # The publisher row establishes the citation. Its translation
            # covers the whole source, so none of it goes into a partial receipt.
            return {
                **extent, "status": "cited", "source_id": payload["source_id"],
                "edition": payload["edition"],
            }
        return {**payload, **extent, "status": "verified"}
