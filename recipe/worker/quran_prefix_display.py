"""Release the whole publisher verse when heard words identify its Qur'an source."""
from lookup import bounds
from quran_fuzzy import DEFAULT_CONFIDENCE, configure_confidence
from tolerant_lookup import MAX_HINT_WORDS, START_HINT_WORDS, formula_only, words


QURAN_DISPLAY_POLICY = 'whole-verse-fuzzy-v1'
EXACT_QURAN_DISPLAY_POLICY = 'whole-verse-exact-v1'


def publisher_verse(index, result):
    """Keep the actual heard bounds when the confident lookup was clipped."""
    if result['status'] == 'verified_occurrences':
        return {**result, 'occurrences': [publisher_verse(index, row) for row in result['occurrences']]}
    if result['status'] != 'cited':
        return result
    key = result.get('source_id')
    payload = index.payloads.get(('quran', key))
    size = result.get('source_length')
    if (not payload or payload['edition'] != result.get('edition') or type(size) is not int
            or size != len(index.tokens['quran'].get(key, ()))
            or not bounds(result.get('source_start'), result.get('source_end'), size)
            or not all(isinstance(payload.get(k), str) and payload[k].strip() for k in ('arabic', 'english'))):
        return result
    return {**result, 'status': 'verified', 'identified_from_prefix': True,
            'arabic': payload['arabic'], 'english': payload['english']}


class QuranDisplay:
    """Resolve and release Qur'an on the caption display path."""

    def __init__(self, index, confidence=DEFAULT_CONFIDENCE):
        self.index = index
        self.confidence = confidence

    def release(self, heard, start, end, original):
        if original['status'] in {'verified', 'cited', 'verified_occurrences', 'malformed'}:
            return publisher_verse(self.index, original)
        if self.confidence is None:
            return original
        limit = min(len(heard), start + START_HINT_WORDS) if end is None else end
        if not bounds(start, limit, len(heard)) or limit - start > MAX_HINT_WORDS:
            return original
        normalized = words(' '.join(heard[start:limit]))
        if len(normalized) != limit - start or formula_only(normalized):
            return original
        aligner = self.index.quran_aligner
        match = aligner.match(normalized, self.confidence)
        if match is None:
            return original
        sid, alignment = match
        payload = self.index.payloads.get(('quran', sid))
        if not payload or words(payload.get('match_arabic') or payload['arabic']) != aligner.verses[sid]:
            return original
        candidate = publisher_verse(self.index, {
            'status': 'cited', 'source_id': sid, 'edition': payload['edition'],
            'start': start, 'end': limit, 'source_start': alignment.start, 'source_end': alignment.end,
            'source_length': len(aligner.verses[sid]), 'word_alignment': [alignment.matches, alignment.edits],
        })
        return candidate if candidate['status'] == 'verified' else original


class QuranDisplayMixin:
    """Use the display policy with either ordinary or equivalent source lookup."""

    def __init__(self, index, *, scripture_display=None, **options):
        super().__init__(index, **options)
        if scripture_display is None:
            confidence = configure_confidence(self.config.get('quran_fuzzy', {}))
            scripture_display = QuranDisplay(index, confidence=confidence)
        self.scripture_display = scripture_display

    def _lookup(self, heard, name, start, end, **options):
        if name != 'lookup_quran':
            return super()._lookup(heard, name, start, end, **options)
        original = super()._lookup(heard, name, start, end, allow_partial=True)
        return self.scripture_display.release(heard, start, end, original)
