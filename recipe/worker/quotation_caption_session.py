"""Shared quotation markings, prompt and release rules for reviewed captions."""

from collections import defaultdict
import json

from incremental_caption import IncrementalCaptionSession
from offline_caption import interval
from quran_detector import QuranDetector, lookup_regions
from quran_prefix_display import QuranDisplayMixin
from tolerant_lookup import POLICIES, words


SHARED = """Caption the indexed Arabic heard so far. Keep quoted Qur'an and verbatim hadith in the source language.
Automatic quotation marks are possible quotation spans. Keep their words out of generated English. If a mixed span
is unclear leave its English blank. Translate clearly disjoint commentary, including commentary just before or after a
marked span, using exactly its word IDs. Keep intent, uncertainty, negation, and speaker attributions. Hadith told
by meaning is a distinct machine-translated category. You may use earlier word IDs if a meaning is newly clear.
All first_word_id and last_word_id values identify actual displayed words and both are INCLUDED, for every
function and every JSON span. Use the last numbered word of the span, never the ID that follows it. For example,
if words 17 through 19 are marked and the commentary that follows occupies words 20 through 24, mark or look up
17 through 19 and translate commentary 20 through 24. Translate the explanation in its own words and never
quote, reconstruct, or translate the scripture in an adjacent commentary caption."""
PLAIN = """Use no tools. Return exactly one JSON object with a spans array, or WAIT if nothing is ready.
Each span has kind, first_word_id and last_word_id (both inclusive). Allowed kinds are commentary, quran,
hadith and hadith_by_meaning. Include text only for commentary or hadith_by_meaning.
Mark additional suspected quotations with explicit quran or hadith bounds. Leave their text blank."""
TOOLS = """Use emit_commentary for ready commentary and kind=hadith_by_meaning only for reported hadith by meaning.
Use lookup_quran or lookup_hadith for suspected quotations. An approved lookup controls exact source bounds;
use the tool result for source display. You may emit disjoint commentary and look up a quotation in one reply. A result with uncertain
extent must stay in heard Arabic. After a tool reply take another useful action or reply exactly WAIT."""


def review_system_prompt(arm):
    return SHARED + "\n\n" + (PLAIN if arm == "plain" else TOOLS)


HADITH_CUE_ROLES = ("attribution", "leading_qualifier", "trailing_qualifier")
HADITH_CUE_GUIDANCE = """Hadith context cues mark only the words of the possible cue.
An attribution may introduce either verbatim wording or a retelling. Consider qualification before and after
the narration. A meaning cue may introduce the speaker's own explanation. Use hadith_by_meaning when the
speaker conveys an attributed narration in their own wording. Use commentary for the speaker's own explanation.
Keep the existing source checks for verbatim quotations."""


def compile_hadith_cues(config):
    """Normalize the optional phrase lists once for a caption session."""
    rules = config.get("hadith_cues", {})
    if not isinstance(rules, dict) or rules.keys() - set(HADITH_CUE_ROLES):
        raise ValueError("Unknown hadith cue role")
    indexed = defaultdict(list)
    seen = set()
    for role, phrases in rules.items():
        if not isinstance(phrases, list) or any(not isinstance(phrase, str) for phrase in phrases):
            raise ValueError("Hadith cues must be lists of phrases")
        for phrase in phrases:
            tokens = words(phrase)
            if not tokens or not all(tokens) or tokens in seen:
                raise ValueError("Hadith cues need distinct nonempty normalized word sequences")
            seen.add(tokens)
            indexed[tokens[0]].append((role, tokens))
    return {first: sorted(matches, key=lambda match: -len(match[1])) for first, matches in indexed.items()}


def hadith_context_cues(heard, indexed, *, after=0):
    """Return new cue spans in transcript word IDs, including across block boundaries."""
    if not indexed:
        return []
    lookback = max(len(phrase) for matches in indexed.values() for _, phrase in matches) - 1
    offset = max(0, after - lookback)
    tokens = words(" ".join(heard[offset:]))
    cues = []
    for start, first in enumerate(tokens):
        matched_roles = set()
        for role, phrase in indexed.get(first, ()):
            end = start + len(phrase)
            if offset + end > after and role not in matched_roles and tokens[start:end] == phrase:
                matched_roles.add(role)
                cues.append({"role": role, "start": offset + start, "end": offset + end})
    return cues


def quotation_marks(index, heard, config):
    flattened = [(token, i) for i, word in enumerate(heard) for token in words(word)]
    tokens = tuple(token for token, _ in flattened)
    marks = []
    for kind in ("quran", "hadith"):
        found = defaultdict(set)
        width = POLICIES[kind].anchor
        for pos in range(len(tokens) - width + 1):
            hits = index.seeds[kind].get(tokens[pos:pos + width], ())
            if len({identity for identity, _ in hits}) > config["max_seed_identities"]:
                continue
            for identity, offset in hits:
                found[identity, pos - offset].update(range(pos, pos + width))
        for (identity, shift), hit in found.items():
            if len(hit) >= config["minimum_anchor_words"]:
                end = max(hit) + 1
                marks.append({**interval(kind, flattened[min(hit)][1], flattened[end - 1][1] + 1),
                              "detector": "index", "possible_source": identity})
                edge_anchor = config["quran_edge_minimum_anchor_words"]
                if kind == "quran" and end < len(tokens) and all(i in hit for i in range(end - edge_anchor, end)):
                    target = index.tokens[kind][identity]
                    if end - shift < len(target):
                        heard_token, source_token = tokens[end], target[end - shift]
                        if (len(heard_token) == len(source_token) >= 3
                                and sum(a != b for a, b in zip(heard_token, source_token)) == 1):
                            first = flattened[end][1]
                            marks.append({**interval(kind, first, first + 1), "detector": "index_asr_edge",
                                          "possible_source": identity})
        for raw in config["phrases"][kind]:
            phrase = words(raw)
            for pos in range(len(tokens) - len(phrase) + 1):
                if tokens[pos:pos + len(phrase)] != phrase or pos + len(phrase) == len(tokens):
                    continue
                first = flattened[pos + len(phrase)][1]
                if any(row["detector"] == "index" and row["kind"] == kind
                       and first <= row["start"] <= first + 2 for row in marks):
                    continue
                end = min(len(heard), first + config["announcement_following_words"])
                marks.append({**interval(kind, first, end), "detector": "announcement", "phrase": raw})
    return sorted(marks, key=lambda row: (row["start"], row["end"], row["kind"], row["detector"]))


class ReviewSession(IncrementalCaptionSession):
    def __init__(self, index, *, config, arm, clock_ms, prompt_suffix="", use_quran_detector=True, quran_detector=None):
        super().__init__(index, clock_ms=clock_ms, prompt_suffix=prompt_suffix)
        self.messages[0]["content"] = review_system_prompt(arm)
        self.quran_detector = (quran_detector or QuranDetector.discover()) if use_quran_detector and arm == "tools" else None
        self.config = config
        self.cue_index = compile_hadith_cues(config)
        if self.cue_index:
            self.messages[0]["content"] += "\n\n" + HADITH_CUE_GUIDANCE
        self.marks = []
        self.mark_history = []
        self.blocked_drafts = []

    def _lookup(self, heard, name, start, end, **options):
        original = super()._lookup(heard, name, start, end, **options)
        if not self.quran_detector or name != "lookup_quran" or end is None or original["status"] == "malformed":
            return original
        detected = lookup_regions(self.quran_detector, self.index, heard, start, end, original, **options)
        if detected is not original:
            return {**detected, "detector": "quran-detect"}
        return original

    def advance(self, words, *, block_sequence, allow_empty=False):
        if len(words) != len(self.words):
            self.marks = quotation_marks(self.index, words, self.config)
        super().advance(words, block_sequence=block_sequence, allow_empty=allow_empty)
        if self.active:
            marks = sorted({(r["kind"], r["start"], r["end"]) for r in self.marks})
            self.mark_history.append({"block_sequence": block_sequence, "words": list(words), "marks": self.marks})
            self.messages[-1]["content"] += "\nAutomatic quotation marks (both IDs included): " + json.dumps([
                {"kind": kind, "first_word_id": start, "last_word_id": end - 1} for kind, start, end in marks
            ], ensure_ascii=False)
            if self.cue_index and self.snapshot["new_word_ids"]:
                cues = hadith_context_cues(words, self.cue_index, after=self.snapshot["new_word_ids"][0])
                if cues:
                    self.mark_history[-1]["hadith_cues"] = cues
                    self.messages[-1]["content"] += "\nHadith context cues (both IDs included): " + json.dumps([
                        {"role": row["role"], "first_word_id": row["start"], "last_word_id": row["end"] - 1}
                        for row in cues
                    ], ensure_ascii=False)

    def _render(self, drafts=()):
        observed = self.suspects
        self.suspects = dict(observed)
        for row in self.marks:
            key = row["kind"], row["start"]
            previous, extend = self.suspects.get(key, (0, False))
            self.suspects[key] = (max(previous, row["end"]), extend)
        try:
            rendered, blocked = super()._render(drafts)
        finally:
            self.suspects = observed
        for record in rendered:
            if record["status"] in ("held", "cited"):
                record["heard_arabic"] = " ".join(self.words[record["start"]:record["end"]])
                record["heard_label"] = "Heard Arabic transcript"
        return rendered, blocked

    def _bind(self, drafts, attempt, block_sequence, *, close=False):
        results = super()._bind(drafts, attempt, block_sequence, close=close)
        for draft, result in zip(drafts, results, strict=True):
            if result["status"] == "blocked":
                self.blocked_drafts.append({"block_sequence": block_sequence, **draft})
        return results


class QuranDisplayReviewSession(QuranDisplayMixin, ReviewSession):
    """Reviewed tool captions with unconditional whole-verse Qur'an release."""
