"""Sequence overlapping recorded audio through the ordinary offline caption session."""

from collections.abc import Callable, Iterable
from copy import copy, deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
from math import isfinite
from threading import Lock
from time import monotonic

from incremental_caption import IncrementalCaptionSession
from lookup import normalize
from offline_caption import CaptionSession


# The time constraint uses decoder onset evidence only. An untimed decode
# must have an exact normalized lexical seam to discard any repeated words.
ONSET_JITTER_MS = 200
MAX_SEAM_WORDS = 128
MUTABLE_CAPTION_FIELDS = ("suspects", "cache", "scope_holds", "receipts", "attempts", "records", "events")


@dataclass(frozen=True)
class AudioBlock:
    sequence: int
    start_ms: int
    end_ms: int
    audio: bytes = field(repr=False)
    speech_boundary: bool = field(default=False, kw_only=True)
    silent: bool = field(default=False, kw_only=True)
    end_of_stream: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        if any(type(value) is not int or value < 0 for value in (self.sequence, self.start_ms, self.end_ms)):
            raise ValueError("Audio block numbers and source times must be nonnegative integers")
        if type(self.audio) is not bytes:
            raise ValueError("Audio block payload must be immutable bytes")
        if any(type(flag) is not bool for flag in (self.speech_boundary, self.silent, self.end_of_stream)):
            raise ValueError("Audio block flags must be true or false")
        if self.end_ms < self.start_ms or (
            self.end_ms == self.start_ms and (not self.end_of_stream or self.audio)
        ):
            raise ValueError("Only a payload-free end marker may have an empty source interval")
        if not self.silent and not self.audio and self.end_ms > self.start_ms:
            raise ValueError("A non-silent block with elapsed source time needs audio")


@dataclass(frozen=True)
class DecodedWord:
    text: str
    onset_ms: int | float | None = None


@dataclass(frozen=True)
class IndexedWord:
    id: int
    text: str
    onset_ms: int | float | None


@dataclass(frozen=True)
class _BlockIdentity:
    start_ms: int
    end_ms: int
    audio_sha256: str
    speech_boundary: bool
    silent: bool
    end_of_stream: bool

    @classmethod
    def of(cls, block):
        return cls(
            block.start_ms, block.end_ms, sha256(block.audio).hexdigest(),
            block.speech_boundary, block.silent, block.end_of_stream,
        )


@dataclass
class _BufferedBlock:
    block: AudioBlock
    decoded: tuple[DecodedWord, ...] | None = None


def _validate_source_order(earlier, later):
    if not earlier.start_ms <= later.start_ms <= earlier.end_ms <= later.end_ms:
        raise ValueError("Consecutive audio blocks must cover an ordered source timeline without a gap")
    if later.start_ms == later.end_ms and later.start_ms != earlier.end_ms:
        raise ValueError("End marker must follow the last covered source time")


def _validate_decoded(block, values):
    if isinstance(values, str):
        raise ValueError("Decoder must return individual words")
    decoded = []
    last_onset = block.start_ms
    for value in values:
        word = DecodedWord(value) if isinstance(value, str) else value
        if not isinstance(word, DecodedWord) or not isinstance(word.text, str) or word.text.split() != [word.text]:
            raise ValueError("Decoder must return unambiguous single-word tokens")
        onset = word.onset_ms
        if onset is not None:
            if type(onset) not in (int, float) or not isfinite(onset) or not last_onset <= onset < block.end_ms:
                raise ValueError("Decoder source onsets must be ordered and inside the audio block")
            last_onset = onset
        decoded.append(word)
    return tuple(decoded)


def _onsets_agree(old, new, start_ms, end_ms):
    if old.onset_ms is not None and not start_ms <= old.onset_ms < end_ms:
        return False
    if new.onset_ms is not None and not start_ms <= new.onset_ms < end_ms:
        return False
    return (
        old.onset_ms is None or new.onset_ms is None
        or abs(old.onset_ms - new.onset_ms) <= ONSET_JITTER_MS
    )


def _seam(previous, decoded, block, transcript_end):
    """Return the retained decoder tail and the evidence behind duplicate removal."""
    if not decoded or not previous or transcript_end is None or block.start_ms >= transcript_end:
        return decoded, {"status": "none", "overlap_words": 0, "source_range_ms": None}

    start, end = block.start_ms, min(block.end_ms, transcript_end)
    limit = min(len(previous), len(decoded), MAX_SEAM_WORDS)
    old, new = previous[-limit:], decoded[:limit]
    old_keys = tuple(normalize(word.text) or word.text for word in old)
    new_keys = tuple(normalize(word.text) or word.text for word in new)
    matching = next((
        size for size in range(limit, 0, -1)
        if old_keys[-size:] == new_keys[:size] and all(
            _onsets_agree(prior, fresh, start, end)
            for prior, fresh in zip(old[-size:], new[:size], strict=True)
        )
    ), 0)

    if matching:
        tail = decoded[matching:]
        status = "exact"
    elif previous[-1].onset_ms is not None and all(word.onset_ms is not None for word in decoded):
        prior_onset = previous[-1].onset_ms
        tail = tuple(word for word in decoded if word.onset_ms > prior_onset)
        status = "timed"
    else:
        # No deduplication is defensible. Preserve all hypotheses and label
        # the real source overlap; downstream timing must not invent onsets.
        tail = decoded
        status = "unresolved"

    return tail, {
        "status": status, "overlap_words": len(decoded) - len(tail),
        "source_range_ms": [start, end],
    }


def append_decoded_words(previous, decoded, block, transcript_end):
    """Assign stable IDs to fresh words using the ordinary replay seam."""
    tail, seam = _seam(previous, decoded, block, transcript_end)
    onset_floor = next((word.onset_ms for word in reversed(previous) if word.onset_ms is not None), None)
    indexed = []
    unusable = 0
    for number, word in enumerate(tail, start=len(previous)):
        onset = word.onset_ms
        if onset is not None and onset_floor is not None and onset < onset_floor:
            # Preserve the hypothesis at the append boundary, but do not
            # claim an incompatible onset for its new indexed position.
            onset = None
            unusable += 1
        if onset is not None:
            onset_floor = onset
        indexed.append(IndexedWord(number, word.text, onset))
    if unusable:
        seam["unusable_onsets"] = unusable
    words = previous + tuple(indexed)
    return words, tail, seam


class RollingCaption:
    """Commit an append-only transcript and ordered caption releases for a 1× replay."""

    def __init__(
        self, index, decode: Callable[[AudioBlock], Iterable[str | DecodedWord]],
        translator, *, source_origin_ms, monotonic_origin, clock=monotonic, suspect=None,
        incremental=False, on_release=None, release_receipts=False,
        boundary_retry=False, prompt_suffix="", incremental_session=None,
    ):
        if type(source_origin_ms) is not int or source_origin_ms < 0:
            raise ValueError("Expected a nonnegative source-clock origin in milliseconds")
        if type(monotonic_origin) not in (int, float) or not isfinite(monotonic_origin):
            raise ValueError("Expected a finite monotonic clock origin in seconds")
        self.source_origin_ms = source_origin_ms
        self.monotonic_origin = monotonic_origin
        self._clock = clock
        self._decode = decode
        self._translator = translator
        self._suspect = suspect
        self._incremental = incremental
        self._on_release = on_release
        self._boundary_retry = boundary_retry
        if incremental and release_receipts or not incremental and (boundary_retry or prompt_suffix or incremental_session):
            raise ValueError("Replay options do not apply to the selected caption session")
        self._caption = (
            (incremental_session or IncrementalCaptionSession)(index, clock_ms=self._elapsed_ms, prompt_suffix=prompt_suffix)
            if incremental else CaptionSession(index, release_receipts=release_receipts)
        )
        self._words = ()
        self._events = []
        self._identities = {}
        self._pending = {}
        self._next = 0
        self._eos = None
        self._closed = False
        self._transcript_end = None
        self._last_commit = monotonic_origin
        self._lock = Lock()

    @property
    def words(self):
        return self._words

    @property
    def records(self):
        return deepcopy(self._caption.records)

    @property
    def events(self):
        return deepcopy(self._events)

    @property
    def receipts(self):
        return deepcopy(self._caption.receipts)

    @property
    def attempts(self):
        return deepcopy(self._caption.attempts)

    @property
    def messages(self):
        return deepcopy(self._caption.messages) if self._incremental else []

    @property
    def closed(self):
        return self._closed

    def submit(self, block):
        """Buffer a future block, or drain any newly contiguous blocks serially."""
        if not isinstance(block, AudioBlock):
            raise TypeError("Expected a numbered AudioBlock")
        with self._lock:
            seen = self._identities.get(block.sequence)
            identity = _BlockIdentity.of(block)
            if seen is not None:
                if seen != identity:
                    raise ValueError("Audio block identity conflict")
                if block.sequence != self._next:
                    return {"status": "duplicate", "processed": []}
                # An identical retry of an uncommitted head can resume after
                # an exception, reusing the decoded words if they were ready.
            else:
                self._accept(block, identity)

            processed = []
            while self._next in self._pending:
                buffered = self._pending[self._next]
                processed.append(self._commit_block(buffered))
                del self._pending[self._next]
                self._next += 1
            return {"status": "processed" if processed else "buffered", "processed": processed}

    def _accept(self, block, identity):
        number = block.sequence
        if self._eos is not None and (number > self._eos or block.end_of_stream):
            raise ValueError("Audio block conflicts with the accepted end-of-stream position")
        if block.end_of_stream and any(sequence > number for sequence in self._identities):
            raise ValueError("End marker precedes already accepted audio blocks")
        if number == 0 and block.start_ms != self.source_origin_ms:
            raise ValueError("The first audio block does not begin at the source-clock origin")
        previous = self._identities.get(number - 1)
        following = self._identities.get(number + 1)
        if previous is not None:
            _validate_source_order(previous, identity)
        if following is not None:
            _validate_source_order(identity, following)
        if block.end_of_stream:
            self._eos = number
        self._identities[number] = identity
        self._pending[number] = _BufferedBlock(block)

    def _commit_block(self, buffered):
        block = buffered.block
        if buffered.decoded is None:
            buffered.decoded = () if block.silent or not block.audio else _validate_decoded(block, self._decode(block))
        first_new_id = len(self._words)
        words, tail, seam = append_decoded_words(
            self._words, buffered.decoded, block, self._transcript_end
        )
        if self._incremental:
            next_caption, events = self._advance_caption(words, block)
        else:
            next_caption, events = self._historical_caption(words, tail, block)

        committed = self._clock()
        if type(committed) not in (int, float) or not isfinite(committed) or committed < self._last_commit:
            raise ValueError("The replay monotonic clock moved backwards")
        at_ms = round((committed - self.monotonic_origin) * 1000, 6)
        emitted = events if self._incremental or self._on_release is not None else [
            {**row, "block_sequence": block.sequence, "emitted_at_ms": at_ms}
            for row in events
        ]
        new_ids = list(range(first_new_id, len(words)))
        self._caption, self._words = next_caption, words
        if not self._incremental:
            self._events.extend(emitted)
        self._last_commit = committed
        # A block can confirm overlapping words without adding any IDs.
        if buffered.decoded:
            self._transcript_end = block.end_ms
        self._closed = block.end_of_stream
        return {
            "sequence": block.sequence,
            "source_start_ms": block.start_ms,
            "source_end_ms": block.end_ms,
            "new_word_ids": new_ids,
            "seam": seam,
            "events": deepcopy(emitted),
            "committed_at_ms": at_ms,
            "end_of_stream": block.end_of_stream,
        }

    def _elapsed_ms(self):
        return round((self._clock() - self.monotonic_origin) * 1000, 6)

    def _advance_caption(self, words, block):
        start = len(self._events)
        next_caption = self._caption.fork()
        failed = next_caption.attempts and next_caption.attempts[-1]["status"] in {
            "empty", "malformed", "transport_error", "turn_limit",
        }
        boundary = block.speech_boundary or block.end_of_stream
        # On the attribution arm, keep unsubmitted words until a failed snapshot
        # gets a boundary retry. The ordinary session has no such gate.
        if not (self._boundary_retry and failed and not boundary):
            next_caption.advance(
                [word.text for word in words], block_sequence=block.sequence,
                **({"allow_empty": True} if block.end_of_stream and next_caption.flush_at_end else {}),
            )
        if not next_caption.active:
            next_caption.tick(block_sequence=block.sequence)
        self._caption, self._words = next_caption, words
        self._publish(next_caption)
        next_caption.complete_sources()
        self._publish(next_caption)
        while next_caption.active:
            messages = next_caption.request()
            try:
                message = self._translator(messages)
            except OSError:
                next_caption.accept(None, transport_error=True)
            else:
                next_caption.accept(message)
            self._publish(next_caption)
        if block.end_of_stream:
            next_caption.finish(block_sequence=block.sequence)
            self._publish(next_caption)
        return next_caption, self._events[start:]

    def _publish(self, caption):
        for row in caption.timed_events[len(self._events):]:
            self._events.append(row)
            if self._on_release is not None:
                self._on_release(deepcopy(row))

    def _historical_caption(self, words, tail, block):
        boundary = block.speech_boundary or block.end_of_stream
        deferred_retry = self._caption.retry_pending and boundary and (not block.silent or block.end_of_stream)
        run_caption = bool(words and (tail or deferred_retry))

        # Fork the small session state before work that can fail. A failed
        # external call cannot publish partial state or allocate a word ID.
        next_caption = copy(self._caption)
        for name in MUTABLE_CAPTION_FIELDS:
            setattr(next_caption, name, getattr(self._caption, name).copy())
        events = []

        def publish(event):
            released = {**event, "block_sequence": block.sequence, "emitted_at_ms": self._elapsed_ms()}
            events.append(released)
            self._on_release(deepcopy(released))

        if self._on_release is not None:
            next_caption.on_commit = publish
        if run_caption:
            suspected = self._suspect(words, block) if self._suspect is not None else ()
            caption = next_caption.process(
                [word.text for word in words], self._translator, suspected,
                speech_boundary=boundary,
            )
            if self._on_release is None:
                events = caption["events"]
        next_caption.on_commit = None
        if block.end_of_stream:
            next_caption.suspects = {
                key: (end, False) for key, (end, _) in next_caption.suspects.items()
            }
        return next_caption, events
