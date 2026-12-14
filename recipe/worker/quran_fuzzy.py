"""Align a heard word span to a contiguous part of a Qur'an verse."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import ceil

# Scores in quarter-word units. A one-letter match still counts toward coverage.
EXACT = 4
NEAR = 3
EDIT = -4
NEGATIVE = (-10_000, 0, 0, 0, False, False)


@dataclass(frozen=True)
class Confidence:
    method = "points"

    minimum_words: int
    minimum_percent: int
    margin: int


@dataclass(frozen=True)
class IoUConfidence:
    method = "iou"

    minimum_words: int = 4
    minimum_iou_percent: int = 80
    runner_up_iou_percent: int = 45


DEFAULT_CONFIDENCE = IoUConfidence()


def configure_confidence(settings):
    """Read IoU thresholds or the explicit legacy point configuration."""
    if not isinstance(settings, dict):
        raise ValueError('Qur’an fuzzy settings must be an object')
    method = settings.get('method', DEFAULT_CONFIDENCE.method)
    if method == 'iou':
        limits = {'minimum_words': (1, None), 'minimum_iou_percent': (1, 100), 'runner_up_iou_percent': (0, 100)}
        default = DEFAULT_CONFIDENCE
    elif method == 'points':
        limits = {'minimum_words': (1, None), 'minimum_percent': (1, 100), 'margin': (0, None)}
        default = Confidence(3, 80, 33)
    else:
        raise ValueError('Unknown Qur’an fuzzy confidence method')
    values = vars(default).copy()
    for key, value in settings.items():
        if key == 'method':
            continue
        if key not in limits:
            raise ValueError(f'Unknown Qur’an fuzzy setting: {key}')
        low, high = limits[key]
        if type(value) is not int or value < low or (high is not None and value > high):
            raise ValueError(f'Invalid Qur’an fuzzy setting: {key}')
        values[key] = value
    return type(default)(**values)


@dataclass(frozen=True)
class Alignment:
    score: int
    matches: int
    edits: int
    start: int
    end: int
    heard_edges_matched: bool


@dataclass(frozen=True)
class IoUAlignment:
    matches: int
    union: int
    start: int
    end: int

    @property
    def edits(self):
        return self.union - self.matches


def align_iou(masks, heard_count):
    """Maximize ordered fuzzy overlap over contiguous source stretches."""
    best = None
    for start, first in enumerate(masks):
        if not first:
            continue
        state = 0
        matches = 0
        for end in range(start, len(masks)):
            stretch = end - start + 1
            if best is not None and heard_count * best.union < stretch * best.matches:
                break
            mask = masks[end]
            if not mask:
                continue
            # The set bits mark increases in the LCS length across the heard prefix.
            union = state | mask
            state = union & ~(union - ((state << 1) | 1))
            overlap = state.bit_count()
            if overlap == matches:
                continue
            matches = overlap
            size = heard_count + stretch - matches
            if (best is None or matches * best.union > best.matches * size
                    or matches * best.union == best.matches * size and matches > best.matches):
                best = IoUAlignment(matches, size, start, end + 1)
    return best


def matched_wording(heard, source, masks):
    """Recover one longest ordered pairing for the winning stretch."""
    lengths = [[0] * (len(source) + 1) for _ in range(len(heard) + 1)]
    for i in reversed(range(len(heard))):
        for j in reversed(range(len(source))):
            if masks[j] & (1 << i):
                lengths[i][j] = 1 + lengths[i + 1][j + 1]
            else:
                lengths[i][j] = max(lengths[i + 1][j], lengths[i][j + 1])
    i = j = 0
    pairs = []
    while i < len(heard) and j < len(source) and lengths[i][j]:
        if masks[j] & (1 << i):
            pairs.append((i, source[j]))
            i += 1
            j += 1
        elif lengths[i][j + 1] == lengths[i][j]:
            j += 1
        else:
            i += 1
    return tuple(word for _, word in pairs), bool(pairs) and pairs[0][0] == 0 and pairs[-1][0] == len(heard) - 1


def align_words(heard, source, near):
    """Allow free verse words outside the alignment, charging all heard words."""
    # Each cell also records whether the first and most recent heard words
    # matched. A source deletion does not consume a heard word.
    previous = [(0, 0, 0, j, False, False) for j in range(len(source) + 1)]
    for position, (token, neighbors) in enumerate(zip(heard, near, strict=True)):
        score, matched, negative_edits, start, first, _ = previous[0]
        current = [(score + EDIT, matched, negative_edits - 1, start, first, False)]
        for j, word in enumerate(source, 1):
            score, matched, negative_edits, start, first, _ = previous[j - 1]
            exact = bool(token) and token == word
            if exact or word in neighbors:
                diagonal = (score + (EXACT if exact else NEAR), matched + 1, negative_edits,
                            start, first or position == 0, True)
            else:
                diagonal = (score + EDIT, matched, negative_edits - 1, start, first, False)
            above = previous[j]
            left = current[-1]
            current.append(max(
                diagonal,
                (above[0] + EDIT, above[1], above[2] - 1, above[3], above[4], False),
                (left[0] + EDIT, left[1], left[2] - 1, *left[3:]),
            ))
        previous = current
    # Pick the best ending without charging unspoken words after it.
    cell, end = max(((cell, pos) for pos, cell in enumerate(previous) if cell[1]),
                    key=lambda row: (*row[0][:3], -row[0][3], -row[1]),
                    default=(NEGATIVE, 0))
    score, matched, negative_edits, start, first, last = cell
    return Alignment(score, matched, -negative_edits, start, end, first and last)


class QuranAligner:
    """Re-use the index's normalized verse tokens for candidate search and alignment."""

    def __init__(self, verses):
        self.verses = verses
        self.postings = defaultdict(set)
        self.insertions = defaultdict(set)
        self.substitutions = defaultdict(set)
        for sid, tokens in verses.items():
            for word in tokens:
                self.postings[word].add(sid)
        for word in self.postings:
            for i in range(len(word)):
                deleted = word[:i] + word[i + 1:]
                self.insertions[deleted].add(word)
                self.substitutions[len(word), i, deleted].add(word)

    @lru_cache(maxsize=8192)
    def neighbors(self, word):
        if not word:
            return frozenset()
        near = set(self.insertions.get(word, ()))
        if word in self.postings:
            near.add(word)
        for i in range(len(word)):
            deleted = word[:i] + word[i + 1:]
            if deleted and deleted in self.postings:
                near.add(deleted)
            near.update(self.substitutions.get((len(word), i, deleted), ()))
        return frozenset(near)

    @lru_cache(maxsize=4096)
    def ranked(self, heard, potential_floor):
        near = tuple(self.neighbors(word) for word in heard)
        candidates = Counter()
        for words in near:
            candidates.update(set().union(*(self.postings[word] for word in words)))
        ranked = []
        for sid, potential in candidates.items():
            if potential >= potential_floor:
                aligned = align_words(heard, self.verses[sid], near)
                ranked.append((sid, aligned))
        return sorted(ranked, key=lambda row: (-row[1].score, -row[1].matches, row[1].edits, row[0]))

    def match(self, heard, confidence):
        if isinstance(confidence, IoUConfidence):
            return self.match_iou(heard, confidence)
        # An unaligned candidate with fewer than this many possible matches
        # cannot win or come within the requested margin of a passing result.
        minimum_matches = max(confidence.minimum_words, ceil(len(heard) * confidence.minimum_percent / 100))
        if len(heard) < minimum_matches:
            return None
        minimum_score = min(NEAR * count + EDIT * (100 * count // confidence.minimum_percent - count)
                            for count in range(minimum_matches, len(heard) + 1))
        floor = max(1, ceil((minimum_score - confidence.margin + 1 - EDIT * len(heard)) / (EXACT - EDIT)))
        ranked = self.ranked(heard, floor)
        if not ranked:
            return None
        sid, best = ranked[0]
        # Preserve the hold when an approximate hint includes unaligned edge words.
        if (not best.heard_edges_matched or best.matches < minimum_matches or
                100 * best.matches < confidence.minimum_percent * (best.matches + best.edits)):
            return None
        phrase = self.verses[sid][best.start:best.end]
        for other_id, other in ranked[1:]:
            if best.score - other.score >= confidence.margin:
                break
            if self.verses[other_id][other.start:other.end] != phrase:
                return None
        return sid, best

    @lru_cache(maxsize=4096)
    def ranked_iou(self, heard, potential_floor):
        masks = defaultdict(int)
        potential = Counter()
        for i, word in enumerate(heard):
            neighbors = self.neighbors(word)
            for neighbor in neighbors:
                masks[neighbor] |= 1 << i
            potential.update(set().union(*(self.postings[token] for token in neighbors)))
        ranked = []
        for sid, count in potential.items():
            if count >= potential_floor:
                source_masks = [masks.get(token, 0) for token in self.verses[sid]]
                alignment = align_iou(source_masks, len(heard))
                if alignment:
                    ranked.append((sid, alignment))
        ranked.sort(key=lambda row: (-row[1].matches / row[1].union, -row[1].matches, row[0]))
        return ranked, dict(masks)

    def match_iou(self, heard, confidence):
        n = len(heard)
        if n < confidence.minimum_words:
            return None
        # Intersection is at most the potential match count and union is at least n.
        potential_to_win = ceil(n * confidence.minimum_iou_percent / 100)
        potential_to_block = n * confidence.minimum_iou_percent * confidence.runner_up_iou_percent // 10_000 + 1
        ranked, masks = self.ranked_iou(heard, min(potential_to_win, potential_to_block))
        if not ranked:
            return None
        sid, best = ranked[0]
        if best.matches < confidence.minimum_words or 100 * best.matches < confidence.minimum_iou_percent * best.union:
            return None

        def wording(verse, alignment):
            stretch = self.verses[verse][alignment.start:alignment.end]
            return matched_wording(heard, stretch, [masks.get(word, 0) for word in stretch])

        words, edges = wording(sid, best)
        if not edges:
            return None
        for other_id, other in ranked[1:]:
            if 100 * other.matches * best.union <= confidence.runner_up_iou_percent * best.matches * other.union:
                break
            if wording(other_id, other)[0] != words:
                return None
        return sid, best
