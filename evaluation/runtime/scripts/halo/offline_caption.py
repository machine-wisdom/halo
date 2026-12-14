"""Emit source-backed caption records from cumulative offline word blocks."""

import json
from copy import deepcopy
from itertools import groupby
from pathlib import Path

from lookup import bounds
from passage_run import decode_spans, offsets
from serving.source_render import overlaps, release_sources, source_render, validate_source
from tolerant_lookup import MAX_HINT_WORDS


QUOTE_KINDS = {"quran", "hadith"}
SPOKEN_KINDS = {"commentary", "hadith_by_meaning"}
MAX_TURNS = 4
PROMPT = Path(__file__).with_name("serving") / "prompt.txt"
RECORD_METADATA = {"record_id", "attempt", "replaces"}


def interval(kind, start, end):
    return {"kind": kind, "start": start, "end": end}


def proposals(content, word_count):
    if content is None:
        return [], "empty"
    if not isinstance(content, str):
        return [], "malformed"
    content = content.strip()
    if not content:
        return [], "empty"
    if content.startswith("```") and content.endswith("```") and "\n" not in content:
        return [], "malformed"
    spans = decode_spans(content)
    if spans is None:
        return [], "malformed"
    if not spans:
        return [], "empty"

    accepted = []
    unsafe_quotes = []
    malformed = False
    previous_start = -1
    for span in spans:
        if not isinstance(span, dict):
            malformed = True
            continue
        start, end = offsets(span, inclusive=True)
        kind, text = span.get("kind"), span.get("text")
        if not bounds(start, end, word_count) or not isinstance(kind, str):
            malformed = True
            continue
        row = interval(kind, start, end)
        if kind in QUOTE_KINDS:
            if text is None or text == "":
                accepted.append(row)
            else:
                unsafe_quotes.append(row)
                malformed = True
        elif kind in SPOKEN_KINDS and isinstance(text, str) and text.strip():
            accepted.append({**row, "english": text})
        else:
            malformed = True
        malformed |= start < previous_start
        previous_start = start
    disjoint = [
        row for row in accepted
        if not any(
            other is not row and overlaps(row, other)
            for other in [*accepted, *unsafe_quotes]
        )
    ]
    return disjoint, "malformed" if malformed or len(disjoint) != len(accepted) else None


def has_matching_span(receipt, spans):
    return any(span["kind"] == receipt["kind"] and overlaps(receipt, span) for span in spans)


def provisional_hold(receipt):
    result = receipt["result"]
    return result["status"] in {"held", "unresolved"} and not bounds(
        result.get("start"), result.get("end"), receipt["available_words"]
    )


def render_records(words, drafts, suspects, prior, receipts, digest, *,
                   release_receipts=False, reject_spoken_conflicts=False):
    """Bind source evidence, then render commentary only outside protected spans."""
    size = len(words)
    released = {
        (row["kind"], row["start"], row["end"]): row
        for row in release_sources(receipts, size, digest)
        if row["kind"] == "quran" or not has_matching_span({**row, "kind": "quran"}, suspects)
    } if release_receipts else {}
    accepted = [] if release_receipts else validate_source(receipts, size)
    unique = {}
    for row in accepted:
        key = (row["kind"], row["start"], row["end"], row["result"]["source_id"])
        unique.setdefault(key, row)
    unique_receipts = list(unique.values())
    qualified = [
        row for row in unique_receipts
        if has_matching_span(row, [*drafts, *suspects, *prior])
        and not any(other is not row and overlaps(row, other) for other in unique_receipts)
        and not (row["kind"] == "hadith" and has_matching_span(
            {**row, "kind": "quran"}, suspects
        ))
    ]

    covered = [None] * size
    for row in [*qualified, *released.values()]:
        start, end = row["start"], row["end"]
        covered[start:end] = [interval(row["kind"], start, end)] * (end - start)

    # A lookup with aligned words still protects them if binding cannot release it.
    protected_statuses = {"held", "verified"}
    if release_receipts:
        protected_statuses.add("cited")
    protected = [
        interval(row["kind"], row["start"], row["end"])
        for row in receipts
        if (
            row["result"]["status"] in protected_statuses
            or release_receipts and row["result"]["status"] == "unresolved"
            and bounds(row["result"].get("start"), row["result"].get("end"), size)
        ) and bounds(row["start"], row["end"], size)
    ]
    for row in sorted([*suspects, *protected], key=lambda row: row["kind"] != "quran"):
        for position in range(row["start"], row["end"]):
            if covered[position] is None:
                covered[position] = row

    suppressed = False
    if reject_spoken_conflicts:
        # Scripture takes precedence before comparing generated spans. A draft
        # already blocked by scripture cannot veto another, disjoint draft.
        eligible = [row for row in drafts if not any(covered[row["start"]:row["end"]])]
        prior = [row for row in prior if not any(covered[row["start"]:row["end"]])]
        suppressed = len(eligible) != len(drafts)
        drafts = [
            row for row in eligible
            if not any(row != other and overlaps(row, other) for other in (*prior, *eligible))
        ]

    for row in [*drafts, *prior]:
        if row["kind"] not in SPOKEN_KINDS:
            continue
        start, end = row["start"], row["end"]
        overlap = any(covered[start:end])
        if overlap:
            suppressed |= any(
                cell is not None and cell["kind"] in QUOTE_KINDS
                for cell in covered[start:end]
            ) and row in drafts
        else:
            spoken = {key: row[key] for key in ("kind", "start", "end", "english")}
            covered[start:end] = [spoken] * (end - start)

    model_spans = []
    gaps = set()
    start = 0
    for row, group in groupby(covered):
        end = start + sum(1 for _ in group)
        proposal = {
            "kind": row["kind"] if row is not None else "commentary",
            "first_word_id": start,
            "last_word_id": end - 1,
        }
        if row is None:
            gaps.add((start, end))
            proposal["text"] = ""
        elif row["kind"] in SPOKEN_KINDS:
            proposal["text"] = row["english"]
        model_spans.append(proposal)
        start = end

    # Only canonical verified receipts enter the verified binding step. Held
    # receipts can add provenance but can never supply text.
    trace = qualified + [
        row for row in receipts
        if row["result"]["status"] == "held" and not row["cached"]
    ]
    bound = source_render(json.dumps({"spans": model_spans}), trace, size)
    records = []
    for record in bound["captions"]:
        kind, start, end = record["kind"], record["start"], record["end"]
        if (kind, start, end) in released:
            record = released[kind, start, end]
        elif (start, end) in gaps:
            record = {**interval("gap", start, end), "status": "gap"}
        elif kind in QUOTE_KINDS and record["status"] != "verified":
            record.update(status="held", source_index_sha256=digest)
        elif kind in SPOKEN_KINDS:
            record["status"] = "translated"
            if kind == "hadith_by_meaning":
                record["label"] = "Hadith narrated by meaning · Machine translated"
        records.append(record)
    return records, suppressed


class CaptionSession:
    """Keep tool receipts and emitted revisions for one append-only transcript."""

    def __init__(self, index, *, release_receipts=False):
        self.index = index
        self.release_receipts = release_receipts
        self.on_commit = None
        self.words = ()
        self.suspects = {}
        self.cache = {}
        self.scope_holds = {}
        self.receipts = []
        self.attempts = []
        self.records = []
        self.events = []
        self.retry_pending = False
        self.prompt = PROMPT.read_text()

    def process(self, words, translator, suspected=(), *, speech_boundary=True):
        """Run scripted or real translator turns, retrying one failed final at a boundary."""
        if isinstance(words, str):
            raise ValueError("Expected indexed words, one string per word")
        words = tuple(words)
        if not words or any(not isinstance(word, str) or word.split() != [word] for word in words):
            raise ValueError("Expected a nonempty sequence of indexed Arabic words")
        if words[:len(self.words)] != self.words:
            raise ValueError("Word blocks must be an append-only cumulative transcript")
        updated = dict(self.suspects)
        for kind, start, end in suspected:
            if (
                not isinstance(kind, str) or kind not in QUOTE_KINDS
                or not bounds(start, len(words) if end is None else end, len(words))
            ):
                raise ValueError("Suspected quotation is outside the supplied transcript")
            key = (kind, start)
            protected = updated.get(key, (len(words), False))[0] if end is None else end
            updated[key] = (protected, end is None)
        self.words, self.suspects = words, updated

        first_event = len(self.events)
        if self.retry_pending:
            if speech_boundary:
                self._attempt(translator, retry=True)
                self.retry_pending = False
        elif not self._attempt(translator, retry=False):
            if speech_boundary:
                self._attempt(translator, retry=True)
            else:
                self.retry_pending = True

        return deepcopy({
            "records": self.records,
            "events": self.events[first_event:],
            "receipts": self.receipts,
            "attempts": self.attempts,
        })

    def _attempt(self, translator, *, retry):
        number = len(self.attempts) + 1
        receipts_start, events_start = len(self.receipts), len(self.events)
        messages = [
            {"role": "system", "content": self.prompt},
            {"role": "user", "content": "\n".join(
                f"{i} {word}" for i, word in enumerate(self.words)
            )},
        ]
        if retry:
            messages[1]["content"] += "\nRetry at the speech boundary. Return the ordered caption spans."
        raw, turns, failure = self._run_model(translator, messages, number)
        drafts, malformed = proposals(raw, len(self.words))
        rendered, suppressed = self._render(drafts)
        self._commit(rendered, number)
        status = failure or malformed
        if not status:
            status = "incomplete" if suppressed or any(
                row["status"] == "gap" for row in rendered
            ) else "complete"
        self.attempts.append({
            "attempt": number,
            "retry": retry,
            "status": status,
            "final": raw,
            "turns": turns,
            "receipt_ids": [row["call_id"] for row in self.receipts[receipts_start:]],
            "event_ids": [row["record_id"] for row in self.events[events_start:]],
        })
        return status == "complete"

    def _render(self, drafts):
        trusted = [
            interval(kind, start, end)
            for (kind, start), (end, _) in self.suspects.items()
        ]
        return render_records(
            self.words, drafts, trusted, self.records, self.receipts, self.index.digest,
            release_receipts=self.release_receipts,
        )

    def _run_model(self, translator, messages, attempt):
        turns = []
        for turn in range(1, MAX_TURNS + 1):
            message = translator(deepcopy(messages))
            turns.append(deepcopy(message))
            if not isinstance(message, dict):
                return message, turns, "malformed"
            calls = message.get("tool_calls")
            if calls is None or calls == []:
                return message.get("content"), turns, None
            if not isinstance(calls, list):
                return message.get("content"), turns, "malformed"
            messages.append({**message, "role": "assistant"})
            for ordinal, call in enumerate(calls, 1):
                receipt = self._receipt(call, attempt, turn, ordinal)
                self.receipts.append(receipt)
                observation = {
                    "role": "tool",
                    "tool_call_id": receipt["model_call_id"] or receipt["call_id"],
                    "content": json.dumps(receipt["result"], ensure_ascii=False),
                }
                function = call.get("function") if isinstance(call, dict) else None
                name = function.get("name") if isinstance(function, dict) else None
                if isinstance(name, str) and name:
                    observation["name"] = name
                messages.append(observation)
            if self.release_receipts:
                # Validate the whole tool batch together before releasing any of it.
                rendered, _ = self._render([])
                self._commit([row for row in rendered if row["status"] != "gap"], attempt)
        return None, turns, "turn_limit"

    def _receipt(self, call, attempt, turn, ordinal, *, refine_hints=False):
        call = call if isinstance(call, dict) else {}
        function = call.get("function")
        function = function if isinstance(function, dict) else {}
        name = function.get("name")
        kind = name.removeprefix("lookup_") if isinstance(name, str) else None
        model_id = call.get("id") if isinstance(call.get("id"), str) else None
        try:
            args = json.loads(function.get("arguments"))
        except (TypeError, ValueError):
            args = None
        start, end = offsets(args, inclusive=True) if isinstance(args, dict) else (None, None)
        receipt = {
            "call_id": f"a{attempt}-t{turn}-c{ordinal}",
            "model_call_id": model_id,
            "attempt": attempt,
            **interval(kind, start, end),
            "hint_start": start,
            "hint_end": end,
            "cached": False,
            "source_index_sha256": self.index.digest,
        }
        if (
            kind not in QUOTE_KINDS or name != f"lookup_{kind}" or not model_id
            or not isinstance(args, dict) or set(args) != {"first_word_id", "last_word_id"}
            or not bounds(start, end, len(self.words)) or end - start > MAX_HINT_WORDS
        ):
            return {**receipt, "result": {"status": "malformed"}}

        request_key = (kind, start, end)
        candidates = [
            (key, scope) for key, scope in self.suspects.items()
            if key[0] == kind and key[1] < end and start < scope[0]
        ]
        scope_key, scope = candidates[0] if len(candidates) == 1 else (None, None)
        prior = self.cache.get(request_key)
        if prior and prior["result"]["status"] in {"verified", "verified_occurrences"}:
            return self._reuse(receipt, prior)
        if scope:
            observed = len(self.words) if scope[1] else scope[0]
        else:
            observed = len(self.words) if self.release_receipts else end
        held = self.scope_holds.get(scope_key, prior)
        if held and (
            observed <= held["observed_end"] or len(self.words) <= held["available_words"]
        ):
            return self._reuse(receipt, held)

        if held:
            # Starting from the previous match allows a quote to finish anywhere
            # inside the newly observed scope. The held words must still be covered.
            lookup_start, lookup_end = held["start"], None
            lookup_words = self.words[:observed]
        else:
            lookup_start, lookup_end = start, end
            lookup_words = self.words
        options = {"allow_partial": True} if self.release_receipts else {}
        result = self._lookup(lookup_words, name, lookup_start, lookup_end, **options)
        acceptable = {"verified", "cited"} if self.release_receipts else {"verified"}
        if held and result["status"] in acceptable:
            if refine_hints and provisional_hold(held):
                related = overlaps(result, held)
            else:
                related = result["start"] <= held["start"] and held["end"] <= result["end"]
            if not related:
                result = {"status": "held", "reason": "recheck_did_not_cover_held_words"}
        receipt.update(
            result=result,
            lookup_start=lookup_start,
            lookup_end=lookup_end,
            observed_end=observed,
            available_words=len(self.words),
            start=result.get("start", held["start"] if held else start),
            end=result.get("end", held["end"] if held else end),
        )
        self.cache[request_key] = receipt
        if scope_key is not None:
            if result["status"] in {"verified", "verified_occurrences"}:
                self.scope_holds.pop(scope_key, None)
            else:
                self.scope_holds[scope_key] = receipt
        return receipt

    def _lookup(self, heard, name, start, end, **options):
        return self.index.lookup(" ".join(heard), name, start, end, **options)

    @staticmethod
    def _reuse(receipt, original):
        return {
            **receipt,
            "cached": True,
            "reused_from_call_id": original["call_id"],
            "result": original["result"],
            "start": original["start"],
            "end": original["end"],
            **{key: original[key] for key in ("lookup_start", "lookup_end", "observed_end", "available_words")},
        }

    def _commit(self, rendered, attempt):
        first_event = len(self.events)
        current = []
        existing = {
            (row["kind"], row["start"], row["end"]): row for row in self.records
        }
        for row in rendered:
            key = (row["kind"], row["start"], row["end"])
            prior = existing.get(key)
            if prior and {key: value for key, value in prior.items() if key not in RECORD_METADATA} == row:
                current.append(prior)
                continue
            event = {
                **row,
                "record_id": f"caption-{len(self.events) + 1}",
                "attempt": attempt,
                "replaces": [old["record_id"] for old in self.records if overlaps(old, row)],
            }
            self.events.append(event)
            current.append(event)
        self.records = current
        if self.on_commit is not None:
            for event in self.events[first_event:]:
                self.on_commit(event)
