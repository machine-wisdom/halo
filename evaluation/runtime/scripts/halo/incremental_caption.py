"""Advance one listener's captions from successive timed word snapshots."""

from collections import Counter
from copy import copy, deepcopy
import json
from math import isfinite

from lookup import bounds
from offline_caption import (
    CaptionSession, MAX_TURNS, SPOKEN_KINDS, interval, proposals, provisional_hold, render_records,
)
from passage_run import offsets, tools
from serving.source_render import release_sources


PROMPT = """Produce streaming English captions for the indexed Arabic heard so far. Each update gives new word IDs, the listener's current captions and open spans. IDs are stable and both tool arguments are inclusive. Translate ready commentary faithfully with emit_commentary. Its default kind is commentary. Set kind to hadith_by_meaning only for a hadith narrated by meaning. Keep the speaker's intent and attributions.

Use lookup_quran and lookup_hadith for suspected Qur'an and verbatim hadith. Their returned bounds are authoritative and end is exclusive. Never emit, translate, finish or paraphrase verbatim scripture yourself. You may emit commentary and look up a disjoint quotation in one reply. Leave unfinished wording open. After a tool reply, do more work only if there is a new useful action. Otherwise reply exactly WAIT with no tools, and resume on the next word update."""

def commentary_tools():
    return [{
        "type": "function",
        "function": {
            "name": "emit_commentary",
            "description": "Publish a ready commentary or hadith-by-meaning span.",
            "parameters": {
                "type": "object",
                "properties": {
                    "first_word_id": {"type": "integer"},
                    "last_word_id": {"type": "integer"},
                    "kind": {"type": "string", "enum": sorted(SPOKEN_KINDS), "default": "commentary"},
                    "text": {"type": "string"},
                },
                "required": ["first_word_id", "last_word_id", "text"],
                "additionalProperties": False,
            },
        },
    }]


def action_tools():
    return [*tools(inclusive=True), *commentary_tools()]


class IncrementalCaptionSession(CaptionSession):
    """Exchange model requests one turn at a time and commit before the next request."""

    allowed_tools = None
    model_suspects = True
    flush_at_end = False

    def __init__(self, index, *, clock_ms, prompt_suffix=""):
        super().__init__(index, release_receipts=True)
        self.clock_ms = clock_ms
        self.messages = [{"role": "system", "content": PROMPT + prompt_suffix}]
        self.timed_events = []
        self.snapshot = None
        self.requested = False
        self.closed = False
        self._last_ms = 0

    def fork(self):
        branch = copy(self)
        for name in (
            "messages", "timed_events", "suspects", "cache", "scope_holds",
            "receipts", "attempts", "records", "events",
        ):
            setattr(branch, name, getattr(self, name).copy())
        return branch

    @property
    def active(self):
        return self.snapshot is not None

    def _now(self):
        stamp = self.clock_ms()
        if type(stamp) not in (int, float) or not isfinite(stamp) or stamp < self._last_ms:
            raise ValueError("The caption session clock must be finite and nondecreasing")
        self._last_ms = stamp
        return stamp

    def advance(self, words, *, block_sequence, allow_empty=False):
        if self.closed or self.active:
            raise RuntimeError("Cannot advance a closed or active caption session")
        if isinstance(words, str):
            raise ValueError("Expected indexed words, one string per word")
        words = tuple(words)
        start = len(self.words)
        if words[:start] != self.words or any(
            not isinstance(word, str) or word.split() != [word] for word in words[start:]
        ):
            raise ValueError("Word updates must be append-only individual words")
        if len(words) == start and not allow_empty:
            return
        self.words = words
        self.snapshot = {
            "attempt": len(self.attempts) + 1,
            "block_sequence": block_sequence,
            "new_word_ids": list(range(start, len(words))),
            "available_at_ms": self._now(),
            "turns": [], "requests": [], "event_ids": [], "receipt_ids": [],
        }
        self._prepare_update()
        self.messages.append({"role": "user", "content": self._update_message()})

    def _update_message(self):
        view = [
            {key: row[key] for key in ("kind", "start", "end", "status", "english", "source_id") if key in row}
            for row in self.records if row["status"] != "held"
        ]
        open_spans = [
            {"kind": row["kind"], "start": row["start"], "end": row["end"]}
            for row in self._render()[0] if row["status"] in ("cited", "held", "gap")
        ]
        numbered = "\n".join(f"{i} {self.words[i]}" for i in self.snapshot["new_word_ids"])
        return (
            f"New word IDs:\n{numbered}\n"
            f"Listener captions: {json.dumps(view, ensure_ascii=False)}\n"
            f"Open spans: {json.dumps(open_spans, ensure_ascii=False)}"
        )

    def _prepare_update(self):
        """Allow a session policy to commit source evidence before building its prompt."""

    def complete_sources(self):
        """Allow an opt-in policy to add a source excerpt after initial publication."""

    def tick(self, *, block_sequence):
        """Advance publication deadlines when an input block adds no words."""

    def request(self):
        if not self.active or self.requested:
            raise RuntimeError("The caption session does not have a request ready")
        self.requested = True
        self.snapshot["requests"].append({
            "started_at_ms": self._now(), "message_count": len(self.messages),
        })
        return deepcopy(self.messages)

    def accept(self, message, *, transport_error=False):
        if not self.requested:
            raise RuntimeError("The caption session does not have a request in flight")
        self.requested = False
        self.snapshot["turns"].append(deepcopy(message))
        if transport_error:
            return self._yield("transport_error")
        if not isinstance(message, dict):
            message = {"tool_calls": False}
        text, calls = message.get("content"), message.get("tool_calls")
        malformed = (text is not None and not isinstance(text, str)) or (
            calls is not None and not isinstance(calls, list)
        )
        admitted = []
        calls = calls if isinstance(calls, list) else ()
        ids = Counter(
            call["id"] for call in calls if isinstance(call, dict) and isinstance(call.get("id"), str)
        )
        for call in calls:
            function = call.get("function") if isinstance(call, dict) else None
            model_id = call.get("id") if isinstance(call, dict) else None
            if (
                not isinstance(model_id, str) or not model_id or ids[model_id] != 1
                or call.get("type") != "function" or not isinstance(function, dict)
                or not isinstance(function.get("name"), str) or not function["name"]
                or self.allowed_tools is not None and function["name"] not in self.allowed_tools
                or not isinstance(function.get("arguments"), str)
            ):
                malformed = True
                continue
            admitted.append({
                "id": model_id, "type": "function",
                "function": {key: function[key] for key in ("name", "arguments")},
            })
        visible_text = text if isinstance(text, str) and (admitted or text == "WAIT" and not malformed) else ""
        assistant = {"role": "assistant", "content": visible_text}
        if admitted:
            assistant["tool_calls"] = admitted
        self.messages.append(assistant)
        if admitted:
            return self._tool_batch(admitted, malformed=malformed)
        if malformed:
            return self._yield("malformed")
        if text == "WAIT":
            return self._yield("wait")
        return self._legacy_final(text)

    def _legacy_final(self, text):
        spans, status = proposals(text, len(self.words))
        if status is not None:
            return self._yield(status)
        drafts = []
        for row in spans:
            if row["kind"] in SPOKEN_KINDS:
                drafts.append({**row, "english": row["english"].strip()})
            elif self.model_suspects:
                self.suspects[row["kind"], row["start"]] = (row["end"], False)
        results = self._bind(drafts, self.snapshot["attempt"], self.snapshot["block_sequence"])
        for draft, result in zip(drafts, results, strict=True):
            self._log_action(draft, result)
        return self._yield("legacy_final")

    def _tool_batch(self, calls, *, malformed):
        attempt = self.snapshot["attempt"]
        turn = len(self.snapshot["turns"])
        responses = []
        drafts = []
        receipts = []
        for ordinal, call in enumerate(calls, 1):
            function = call["function"]
            name = function["name"]
            if name == "emit_commentary":
                drafts.append(self._draft(function))
                responses.append((call, None))
            else:
                receipt = self._receipt(call, attempt, turn, ordinal, refine_hints=True)
                receipts.extend(self._occurrence_receipts(receipt))
                responses.append((call, receipt))
        self.receipts.extend(receipts)
        self.snapshot["receipt_ids"].extend(row["call_id"] for row in receipts)
        results = self._bind(drafts, attempt, self.snapshot["block_sequence"])
        actions = iter(zip(drafts, results, strict=True))
        repeated = True
        request = self.snapshot["requests"][-1]
        for call, receipt in responses:
            if receipt is not None:
                result = receipt["result"]
                repeated &= receipt["cached"] or result["status"] == "malformed"
            else:
                draft, result = next(actions)
                self._log_action(draft, result, call_id=call["id"])
                repeated &= result["status"] != "committed"
            malformed |= result["status"] == "malformed"
            self.messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "name": call["function"]["name"],
                "content": json.dumps(result, ensure_ascii=False),
            })
        request["status"] = "malformed" if malformed else "tools"
        if repeated and not request["committed_record_ids"]:
            return self._yield("malformed" if malformed else "no_progress")
        if turn >= MAX_TURNS:
            return self._yield("turn_limit")
        request["settled_at_ms"] = self._now()
        return None

    @staticmethod
    def _occurrence_receipts(receipt):
        result = receipt["result"]
        if result["status"] != "verified_occurrences":
            return [receipt]
        receipts = []
        for ordinal, occurrence in enumerate(result["occurrences"], 1):
            start, end = occurrence["start"], occurrence["end"]
            row = {
                **receipt, "call_id": f'{receipt["call_id"]}-o{ordinal}', "result": occurrence,
                "start": start, "end": end, "hint_start": start, "hint_end": end,
                "lookup_start": start, "lookup_end": end, "observed_end": end,
            }
            if result.get("detector") == "quran-detect":
                row["quran_detector_call_id"] = receipt["call_id"]
            if receipt["cached"]:
                row["reused_from_call_id"] = f'{receipt["reused_from_call_id"]}-o{ordinal}'
            receipts.append(row)
        return receipts

    def _draft(self, function):
        try:
            args = json.loads(function.get("arguments"))
        except (TypeError, ValueError):
            return None
        if (
            not isinstance(args, dict) or set(args) - {"kind"} != {"first_word_id", "last_word_id", "text"}
        ):
            return None
        start, end = offsets(args, inclusive=True)
        kind, text = args.get("kind", "commentary"), args["text"]
        if (
            not bounds(start, end, len(self.words)) or not isinstance(kind, str) or kind not in SPOKEN_KINDS
            or not isinstance(text, str) or not text.strip()
        ):
            return None
        return {**interval(kind, start, end), "english": text.strip()}

    def _active_hints(self):
        pending = [row for row in self.cache.values() if provisional_hold(row)]
        if not pending:
            return {}

        def source_key(row, result):
            return (row["kind"], row["start"], row["end"], result.get("source_id"), result.get("edition"))

        released = {
            source_key(row, row)
            for row in release_sources(self.receipts, len(self.words), self.index.digest)
        }
        aligned = {}
        for row in self.cache.values():
            result = row["result"]
            key = source_key(row, result)
            if result["status"] in ("cited", "verified") and key in released:
                aligned.setdefault((row["kind"], row["hint_start"]), []).append((key, row))

        active = {}
        for hint in pending:
            # The model may extend the end ID as more words arrive. Only a
            # uniquely supported occurrence at that same anchor clears the hint.
            matches = {
                key for key, row in aligned.get((hint["kind"], hint["hint_start"]), ())
                if row["available_words"] > hint["available_words"] and row["hint_end"] > hint["hint_end"]
                and row["start"] < hint["hint_end"] and hint["hint_start"] < row["end"]
            }
            if len(matches) != 1:
                active[hint["call_id"]] = hint
        return active

    def _render(self, drafts=()):
        prior = [row for row in self.records if row["kind"] in SPOKEN_KINDS]
        active_hints = self._active_hints()
        receipts = [
            row for row in self.receipts
            if not provisional_hold(row) or row["call_id"] in active_hints
        ]
        suspects = [
            interval(kind, start, end) for (kind, start), (end, _) in self.suspects.items()
        ]
        suspects.extend(
            interval(row["kind"], row["hint_start"], row["hint_end"]) for row in active_hints.values()
            if row["result"]["status"] == "unresolved"
        )
        return render_records(
            self.words, drafts, suspects, prior, receipts, self.index.digest,
            release_receipts=self.release_receipts, reject_spoken_conflicts=True,
        )

    def _log_action(self, draft, result, *, call_id=None):
        span = interval(draft["kind"], draft["start"], draft["end"]) if draft else {}
        request = self.snapshot["requests"][-1]
        request.setdefault("commentary_actions", []).append({"call_id": call_id, **span, **result})

    @staticmethod
    def _action_result(draft, current, new_ids):
        if draft is None:
            return {"status": "malformed"}
        row = current.get((draft["kind"], draft["start"], draft["end"], draft["english"]))
        if row is None:
            return {"status": "blocked"}
        record_id = row["record_id"]
        return {"status": "committed" if record_id in new_ids else "unchanged", "record_id": record_id}

    def _bind(self, drafts, attempt, block_sequence, *, close=False):
        rendered, _ = self._render([draft for draft in drafts if draft is not None])
        start = len(self.events)
        self._commit([row for row in rendered if close or row["status"] != "gap"], attempt)
        added = self.events[start:]
        if added:
            at = self._now()
            self.timed_events.extend(
                {**row, "block_sequence": block_sequence, "emitted_at_ms": at} for row in added
            )
        if self.snapshot is None:
            return []
        ids = [row["record_id"] for row in added]
        if self.snapshot["requests"]:
            self.snapshot["requests"][-1]["committed_record_ids"] = ids
        self.snapshot["event_ids"].extend(ids)
        current = {
            (row["kind"], row["start"], row["end"], row.get("english")): row
            for row in self.records
        }
        new_ids = set(ids)
        return [self._action_result(draft, current, new_ids) for draft in drafts]

    def _yield(self, status):
        request = self.snapshot["requests"][-1]
        request.setdefault("status", status)
        request["settled_at_ms"] = self._now()
        self.attempts.append({**self.snapshot, "status": status})
        self.snapshot = None
        return status

    def finish(self, *, block_sequence):
        if self.active:
            raise RuntimeError("Settle the current response before closing the session")
        if not self.closed:
            self._bind((), len(self.attempts), block_sequence, close=True)
            self.closed = True

    def capture(self):
        return deepcopy({
            "records": self.records, "events": self.timed_events,
            "receipts": self.receipts, "attempts": self.attempts, "messages": self.messages,
        })
