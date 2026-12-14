"""Pure helpers for the recorded-sermon demo: sections, the model request, and the playback timeline."""
import json
import re
from difflib import SequenceMatcher

RATE = 16_000
BYTES_PER_MS = RATE // 1000 * 4  # mono float32 PCM
VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
ARMS = ("trained", "glm", "stock")  # the page offers them in this order and opens on the first one it has
LOCAL_ARMS = ("stock", "trained")  # served by our own GPU; "glm" is the hosted comparison

# The caption session the page plays for each model, which is also the one a run uses unless told otherwise. On
# the real-speed clock the plain session keeps the trained 9B about 4 s behind the speaker in whole sentences;
# the training session left it a minute behind in fragments. GLM-5.4 and the stock 9B only show verses on the
# training session.
SHOWN = {"trained": "plain", "stock": "training", "glm": "training"}


def session_for(arm, harness=""):
    """The caption session a run uses: the one named, or the one the page plays for this model."""
    return harness or SHOWN.get(arm, "plain")


def section_folder(arm, harness="plain"):
    """Where a run's sections are saved, under the recording's folder. The page reads section_folder(arm,
    session_for(arm)), so a run started without naming a session is the run the page shows."""
    return arm if harness == "plain" else f"{harness}/{arm}"
GLM_MODEL = "zai-org/GLM-5.4"
GLM_ENDPOINT = "https://inference.baseten.co/v1/chat/completions"


def video_id(url):
    """Accept a bare id or a youtube.com / youtu.be link, including /live/ links."""
    if VIDEO_ID.fullmatch(url):
        return url
    found = re.search(r"(?:v=|youtu\.be/|/live/|/embed/|/shorts/)([A-Za-z0-9_-]{11})(?![A-Za-z0-9_-])", url)
    if not found:
        raise ValueError("Expected a YouTube link or an 11-character video id")
    return found.group(1)


def sections(duration_ms, section_ms, begin_ms=0, end_ms=None):
    """Cut [begin, end) into captioning sections. Each one starts with an empty model context."""
    end_ms = duration_ms if end_ms is None else min(end_ms, duration_ms)
    if section_ms <= 0 or not 0 <= begin_ms < end_ms:
        raise ValueError("Nothing to caption in that range")
    cuts = list(range(begin_ms, end_ms, section_ms))
    # A sliver at the end is not worth a section of its own.
    if len(cuts) > 1 and end_ms - cuts[-1] < section_ms // 4:
        cuts.pop()
    return [(left, right) for left, right in zip(cuts, [*cuts[1:], end_ms])]


def chat_payload(messages, tools, model="besmellm"):
    """The request the training and evaluation harness sends: reasoning off, greedy, fixed seed."""
    return {
        "model": model, "messages": messages, "tools": tools, "tool_choice": "auto", "temperature": 0,
        "seed": 20261208, "max_tokens": 1024, "chat_template_kwargs": {"enable_thinking": False},
    }


def glm_payload(messages, tools):
    """The hosted GLM request used by the repository's comparison study (hosted_caption_review.py)."""
    return {"model": GLM_MODEL, "messages": messages, "tools": tools, "tool_choice": "auto", "max_tokens": 1024,
            "reasoning_effort": "low", "temperature": 0, "seed": 20261208}


def parse_reply(status, raw):
    """Turn a chat completion into the message the caption session accepts."""
    if status != 200:
        raise OSError(f"The model replied {status}")
    choice, = json.loads(raw)["choices"]
    if choice.get("finish_reason") not in {"stop", "tool_calls"}:
        return {"content": None}  # a cut-off reply must not publish a caption
    message = choice["message"]
    return {key: message[key] for key in ("content", "tool_calls") if key in message}


def _span(words, first, last):
    if type(first) is int and type(last) is int and 0 <= first <= last < len(words):
        return " ".join(words[first:last + 1])
    return ""


FALLBACK_PROMPT = ("Translate this Arabic excerpt from a mosque sermon into plain English. "
                   "Reply with the English translation only.")


def held_spans(section):
    """Distinct heard-Arabic spans that ended up held with no source match, in order of appearance."""
    trace = section["trace"]
    words = [word["text"] for word in trace.get("input_words", [])]
    spans = []
    for event in trace.get("events", []):
        start, end = event.get("start"), event.get("end")
        if event.get("status") == "held" and type(start) is int and type(end) is int:
            text = " ".join(words[start:end])
            if text and text not in spans:
                spans.append(text)
    return spans


def fallback_payload(arabic, model="besmellm", hosted=False):
    body = {"model": model, "temperature": 0, "max_tokens": 300, "seed": 20261208,
            "messages": [{"role": "system", "content": FALLBACK_PROMPT}, {"role": "user", "content": arabic}]}
    # The hosted model reasons before it answers; with too few tokens the answer itself comes back empty.
    body.update({"reasoning_effort": "low", "max_tokens": 1500} if hosted
                else {"chat_template_kwargs": {"enable_thinking": False}})
    return body


RETELL_PROMPT = (
    "You caption an Arabic sermon in English. You are given the recognised Arabic that came just before and "
    "just after, for context, and one part to translate. The part may start or stop in the middle of a sentence. Translate only that part, faithfully, in plain English sentences a "
    "listener can follow. Keep who is speaking, negations and numbers exactly. Add nothing that is not in the part."
)
RETELL_WORDS = 5    # fewest uncaptioned words worth a caption of their own
RETELL_CHUNK = 20   # most words in one such caption
RETELL_PHRASE = 8   # a piece may end at punctuation once it has this many words
RETELL_DELAY_MS = 4000  # shown this long after the words were heard, about the live model's usual delay


def leftover(section):
    """Stretches of speech with nothing readable on screen: no caption from the model and no source card in English.

    The live model sometimes writes nothing for a stretch (a lost reply, a hold that never resolved, the
    khutbah's opening), and a caption hidden behind a source card can leave a few of the speaker's own words
    behind. A listener must not be left without words, so these stretches are listed for a second translation.
    Each row has the word range, its Arabic, the words before it for context, and when its last word was heard.
    """
    found = section.get("scripture") or []
    trace = section["trace"]
    words = [word["text"] for word in trace.get("input_words", [])]
    times = word_times(trace)
    covered = set(heard_in([hit for hit in found if shown_source(hit, "")["english"]]))
    for event in trace.get("events", []):
        if (event.get("kind") == "commentary" and event.get("status") not in ("held", "gap") and event.get("english")
                and type(event.get("start")) is int and type(event.get("end")) is int):
            covered.update(range(event["start"], event["end"]))
    rows, run = [], []

    def close():
        if len(run) >= RETELL_WORDS:
            start, end = run[0], run[-1] + 1
            rows.append({"start": start, "end": end, "arabic": " ".join(words[start:end]),
                         "context": " ".join(words[max(0, start - 30):start]),
                         "after": " ".join(words[end:end + 10]),
                         "heard_ms": times.get(end - 1, section["end_ms"])})
        run.clear()

    for word in [*range(len(words)), None]:
        if word is None or word in covered:
            close()
            continue
        run.append(word)
        # A piece ends where the speaker's phrase does, so the model is not handed half a sentence; a stretch
        # with no punctuation is cut at the longest length a listener should wait for.
        ended = words[word].rstrip()[-1:] in ".!?\u061f\u060c\u061b:"
        if len(run) >= RETELL_CHUNK or ended and len(run) >= RETELL_PHRASE:
            close()
    return rows


def retell_payload(context, arabic, model="besmellm", hosted=False, after=""):
    body = {"model": model, "temperature": 0, "max_tokens": 300, "seed": 20261208, "messages": [
        {"role": "system", "content": RETELL_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nPart to translate:\n{arabic}"
                                    + (f"\n\nWhat comes next (do not translate):\n{after}" if after else "")}]}
    body.update({"reasoning_effort": "low", "max_tokens": 1500} if hosted
                else {"chat_template_kwargs": {"enable_thinking": False}})
    return body


FLUENT = (
    "\n\nThe transcript is word for word as spoken. Write the English a listener would read comfortably: leave out "
    "filler words, false starts and repetitions, and write complete sentences. Do not add, drop or soften any "
    "meaning, and never tidy Qur'an or hadith wording: those are looked up, not rewritten."
)

SOURCED = (
    "\n\nAn update may carry \"Verified sources\": the published wording of a verse or narration the speaker has "
    "just recited, found by lookup, with the word IDs where it was heard. The recognizer can mishear a word. When the "
    "speaker repeats, continues or explains a listed source, read the heard words against its wording and translate "
    "what the speaker means."
)

def prompt_suffix(transcript):
    """What a run variant adds to the caption prompt. Variants that add anything run on the plain session only."""
    return (FLUENT if "fluent" in transcript else "") + (SOURCED if transcript.endswith("sourced") else "")


SOURCE_ENGLISH = 600  # most characters of a source's published English shown to the caption model


def sourced_session(find):
    """A replay() session factory for the plain session that also tells the model which sources were verified.

    `find(words)` is the scripture check the page's cards come from: it returns the verified verses and narrations
    in the words heard so far. Each is named to the model once, on the update after it is found, with its published
    wording, so that the speaker's own words about it are read against the source and not only against what the
    recognizer heard. Needs scripts/halo on the path.
    """
    from incremental_caption import IncrementalCaptionSession

    class SourcedSession(IncrementalCaptionSession):
        told = frozenset()

        def advance(self, words, *, block_sequence, allow_empty=False):
            before = len(self.messages)
            super().advance(words, block_sequence=block_sequence, allow_empty=allow_empty)
            if len(self.messages) == before:
                return
            fresh = [row for row in find(list(self.words)) if (row["kind"], row["source"]) not in self.told]
            if fresh:
                self.told = self.told | {(row["kind"], row["source"]) for row in fresh}
                self.messages[-1]["content"] += "\nVerified sources: " + json.dumps([
                    {"kind": row["kind"], "source_id": row["source"], "first_word_id": row["start"],
                     "last_word_id": row["end"] - 1, "arabic": row.get("spoken_arabic") or row["arabic"],
                     "english": row["english"][:SOURCE_ENGLISH]} for row in fresh], ensure_ascii=False)

    return SourcedSession


def refuse_pair(arm, transcript, harness):
    """Raise for a model, recognizer and session that cannot run together, before anything is started."""
    if arm not in ARMS:
        raise ValueError(f"arm is one of {ARMS}")
    if transcript in ("2b-shared", "nano-gpu", "nano-gpu-fluent", "nano-gpu-fluent-sourced", "2b-shared-one") and arm not in LOCAL_ARMS:
        raise ValueError(f"{transcript} puts the recognizer on our own caption GPU; the hosted model has none.")
    if prompt_suffix(transcript) and harness != "plain":
        raise ValueError("A prompt variant is added to the plain session only")


def same_run(saved, wanted):
    """True when a saved section came from the run now asked for, so it may be kept instead of captioned again.

    Sections saved before runs were described carry fewer facts; whatever both sides state has to agree.
    """
    earlier = {"arm": saved.get("arm"), "harness": saved.get("harness"), "end_ms": saved.get("end_ms"),
               "transcript": saved.get("transcript", "verbatim"), **(saved.get("run") or {})}
    return all(earlier[key] == value for key, value in wanted.items() if earlier.get(key) is not None)


def tidy(english):
    """Drop the ellipses the model puts at the ends of a caption that starts or stops mid-sentence."""
    return re.sub(r"\s{2,}", " ", re.sub(r"\s*(?:\u2026|\.{2,})\s*", " ", english)).strip()


def heard_in(rows):
    """The heard word ids that matched the source text of these scripture rows."""
    return {word for row in rows for start, end in row.get("matched") or [[row["start"], row["end"]]]
            for word in range(start, end)}


def shown_source(row, heard):
    """What a card shows for one row of the scripture pass, and how much of the source that is.

    `extent` says it plainly: "whole" (the whole source was recited), "part" (only the recited words of the
    source are shown, with the published English for them when a choice was accepted), "whole for part" (a verse
    recited in part whose recited words could not be cut out: the whole verse, labelled as such) and "heard" (a
    narration recited in part that could not be cut: the reference and the words as heard, no source text).
    """
    part = row.get("part")
    whole = not part or part[1] - part[0] >= part[2]
    if whole:
        return {"status": "verified", "arabic": row["arabic"], "english": row["english"], "partial": False,
                "extent": "whole"}
    if row.get("spoken_english") or "spoken_english" in row and row["kind"] == "hadith":
        return {"status": "verified", "arabic": row["spoken_arabic"], "english": row["spoken_english"],
                "partial": True, "extent": "part"}
    if row["kind"] == "hadith" and row.get("spoken_arabic"):
        return {"status": "verified", "arabic": row["spoken_arabic"], "english": "", "partial": True, "extent": "part"}
    if row["kind"] == "quran":
        return {"status": "verified", "arabic": row["arabic"], "english": row["english"], "partial": True,
                "extent": "whole for part"}
    return {"status": "cited", "arabic": heard, "english": "", "partial": True, "extent": "heard"}


# How the page combines what the model wrote with what the scripture pass found. One saved run plays as any of them.
TECHNIQUES = {
    "listener": "Source cards are added. A model caption is hidden only when a card gives the same recitation in English.",
    "cards": "Source cards are added and no model caption is hidden.",
    "strict": "Source cards are added and every model caption that shares a word with a card is hidden.",
    "sources": "Only the source cards: no model caption is shown.",
    "raw": "Only what the model produced during the run: no scripture pass and nothing filled in afterwards.",
}


def timeline(section, technique="listener", fill=True, debug=False):
    """Flatten one section's trace into caption and tool-call rows on the video clock (milliseconds).

    `technique` is one of TECHNIQUES. `fill` adds the captions translated afterwards for speech the run left with
    nothing on screen; it has no effect on "raw" and "sources". With `debug` the captions a technique hides stay
    in the list, marked `hidden`, so the page can show what was taken off the screen.
    """
    if technique not in TECHNIQUES:
        raise ValueError(f"technique is one of {tuple(TECHNIQUES)}")
    if technique == "raw":
        section = {key: value for key, value in section.items() if key not in ("scripture", "retold")}
    base, trace = section["start_ms"], section["trace"]
    words = [word["text"] for word in trace.get("input_words", [])]
    heard = {block["sequence"]: block["end_ms"] for block in trace.get("decode_blocks", [])}
    captions = []
    for event in trace.get("events", []):
        start, end = event.get("start"), event.get("end")
        arabic = event.get("arabic")
        if not arabic and type(start) is int and type(end) is int:
            arabic = " ".join(words[start:end])
        captions.append({
            "id": f"{base}:{event['record_id']}",
            "replaces": [f"{base}:{old}" for old in event.get("replaces", [])],
            "at_ms": base + round(event["emitted_at_ms"]),
            "heard_ms": heard.get(event.get("block_sequence")),
            "kind": event.get("kind"), "status": event.get("status"),
            "english": tidy(event.get("english") or "") if event.get("kind") == "commentary"
            else event.get("english") or "", "arabic": arabic or "",
            "source": event.get("source_id") or "",
        })
        # A span the model suspected was scripture but no source matched: the optional fill pass translated it.
        if event.get("status") == "held" and arabic in section.get("fallback", {}):
            captions[-1]["machine_english"] = section["fallback"][arabic]
    # The deterministic scripture pass: verified source text replaces whatever the model wrote over those words.
    found = section.get("scripture")
    if found is not None:
        # Source cards that carry English: only these can stand in for what the model wrote.
        # A card can span the speaker's own words between two stretches of a verse: only the words that
        # matched the source count as given by it.
        given = heard_in(found if technique == "strict" else
                         [hit for hit in found if shown_source(hit, "")["english"]])

        def recited(row):  # words of this caption that a source card with English already gives the listener
            event = spans.get(row["id"])
            return 0 if event is None else len(set(range(event["start"], event["end"])) & given)

        spans = {f"{base}:{event['record_id']}": event for event in trace.get("events", [])
                 if type(event.get("start")) is int and type(event.get("end")) is int}
        # The listener has to follow the sermon, so something readable is always shown. A model caption leaves
        # only when it is mostly the recitation itself and a source card gives that recitation in English. A
        # caption that merely touches a verse, or carries commentary around one, is kept, and so is the model's
        # own rendering of a recitation whose card has no English. The raw-Arabic holds go, since this pass is
        # what decides where scripture is.
        def mostly_recited(row):
            event = spans.get(row["id"])
            if event is None or technique == "cards":
                return False
            if technique in ("strict", "sources"):
                return technique == "sources" or recited(row) > 0
            return recited(row) >= max(3, MOSTLY_RECITED * (event["end"] - event["start"]))

        for row in captions:
            if row["status"] in ("held", "gap") or technique == "sources" or mostly_recited(row):
                row["hidden"] = True
        captions = [row for row in captions if debug and row["status"] != "gap" or not row.get("hidden")]
        def outgrown(row):  # earlier cards of the same source that this card repeats and carries further
            part = row.get("part")
            return [[other["start"], other["end"]] for other in found
                    if part and other is not row and other["source"] == row["source"] and other.get("part")
                    and other["end"] <= row["end"] and 0 <= row["start"] - other["start"] < 60
                    and other["part"][0] == part[0] and other["part"][1] < part[1]]

        captions += [{
            "id": f"{base}:scripture-{row['start']}-{row['end']}",
            "replaces": list(dict.fromkeys(
                f"{base}:scripture-{start}-{end}" for start, end in row.get("replaces", []) + outgrown(row))),
            "at_ms": row["heard_ms"] + LOOKUP_MS,
            "heard_ms": row["heard_ms"], "kind": row["kind"], "by": "scripture pass", "source": row["source"],
            **shown_source(row, " ".join(words[row["start"]:row["end"]])),
        } for row in found]
        # Speech the live run left with nothing readable, translated afterwards so the listener is not left
        # without words. Marked as such on the page.
        retold = section.get("retold", {}) if fill and technique != "sources" else {}
        captions += [{
            "id": f"{base}:retold-{row['start']}-{row['end']}", "replaces": [],
            "at_ms": row["heard_ms"] + RETELL_DELAY_MS, "heard_ms": row["heard_ms"],
            "kind": "commentary", "status": "translated", "english": tidy(retold[f"{row['start']}-{row['end']}"]),
            "arabic": row["arabic"], "source": "", "retold": True,
        } for row in leftover(section) if retold.get(f"{row['start']}-{row['end']}")]
        order = {f"{base}:scripture-{row['start']}-{row['end']}": (row["start"], row["end"]) for row in found}
        captions.sort(key=lambda row: (row["at_ms"], order.get(row["id"], (0, 0))))  # verses in recited order
    receipts = {}
    for receipt in trace.get("receipts", []):
        receipts.setdefault((receipt.get("attempt"), receipt.get("model_call_id")), receipt)
    calls = []
    for attempt in trace.get("attempts", []):
        for turn, request in zip(attempt.get("turns", []), attempt.get("requests", [])):
            if not isinstance(turn, dict):
                continue
            at = base + round(request.get("settled_at_ms", request.get("started_at_ms", 0)))
            actions = {row.get("call_id"): row for row in request.get("commentary_actions", [])}
            for call in turn.get("tool_calls") or []:
                function = call.get("function") if isinstance(call, dict) else None
                if not isinstance(function, dict):
                    continue
                try:
                    args = json.loads(function.get("arguments") or "")
                except ValueError:
                    args = None
                args = args if isinstance(args, dict) else {}
                receipt = receipts.get((attempt.get("attempt"), call.get("id")))
                result = receipt["result"] if receipt else actions.get(call.get("id"), {})
                calls.append({
                    "at_ms": at, "name": function.get("name") or "",
                    "heard": _span(words, args.get("first_word_id"), args.get("last_word_id")),
                    "text": args.get("text") if isinstance(args.get("text"), str) else "",
                    "status": result.get("status") or "", "source": result.get("source_id") or "",
                })
    return {
        "start_ms": base, "end_ms": section["end_ms"], "complete": bool(trace.get("complete")),
        "words": len(words), "captions": captions, "calls": calls,
        "model_seconds": round(sum(turn["elapsed_s"] for turn in trace.get("policy_turns", [])), 1),
        "asr_seconds": round(sum(block["decode_s"] for block in trace.get("decode_blocks", [])), 1),
    }


def show_full_verses(run, verse):
    """For a Qur'an verse that was identified from part of its wording, attach the source's whole verse.

    `verse(source_id)` returns (arabic, english) from the source index, or None. The text is never the model's.
    """
    for row in run["captions"]:
        if row["kind"] == "quran" and row["status"] == "cited" and row["source"]:
            found = verse(row["source"])
            if found:
                row["full_arabic"], row["full_english"] = found
    return run


def merge(parts):
    """Join section timelines, in video order, into what the page plays."""
    parts = sorted(parts, key=lambda part: part["start_ms"])
    return {
        "sections": [{key: part[key] for key in ("start_ms", "end_ms", "complete", "words",
                                                 "model_seconds", "asr_seconds")} for part in parts],
        "captions": sorted((row for part in parts for row in part["captions"]), key=lambda row: row["at_ms"]),
        "calls": sorted((row for part in parts for row in part["calls"]), key=lambda row: row["at_ms"]),
    }


def joined(spans):
    """Join (start_ms, end_ms) sections that touch into the ranges of the video that have captions."""
    ranges = []
    for start, end in sorted(spans):
        if ranges and start <= ranges[-1][1]:
            ranges[-1][1] = max(ranges[-1][1], end)
        else:
            ranges.append([start, end])
    return ranges


def session_config(base, experiment):
    """The quotation config of a session that follows a fit: the fit's own matcher settings win.

    `quran_fuzzy` and `hadith_error_tolerant` are carried as the harness's own driver carries them, so a fit that sets
    thresholds, or turns error-tolerant Hadith matching off with `false`, is served the way it was trained.
    """
    return {**base, **{key: experiment[key] for key in ("quran_fuzzy", "hadith_error_tolerant") if key in experiment}}


def matching_record(config, experiment=None):
    """What a saved section says about the error-tolerant matching it was made with, for Qur'an and Hadith.

    For each source: the setting as given ({} is the harness default, False is off) and the thresholds it
    resolved to, so a run can be read without the code that made it. With a fit's experiment, its display
    policy too. Needs scripts/halo on the path.
    """
    from error_tolerant_hadith import configure_hadith_confidence
    from quran_fuzzy import configure_confidence

    def resolved(given, configure):
        if given is False:
            return False
        confidence = configure(given)
        return {"method": confidence.method, **vars(confidence)}

    quran, hadith = config.get("quran_fuzzy", {}), config.get("hadith_error_tolerant", {})
    record = {"quran_fuzzy": quran, "quran_fuzzy_resolved": resolved(quran, configure_confidence),
              "hadith_error_tolerant": hadith,
              "hadith_error_tolerant_resolved": resolved(hadith, configure_hadith_confidence)}
    if experiment is not None:
        record["quran_display_policy"] = experiment.get("quran_display_policy")
    return record


def error_tolerant_hadith_on(config):
    """Whether a session with this config identifies narrations by error-tolerant alignment (the harness default)."""
    return config.get("hadith_error_tolerant", {}) is not False


def training_session(experiment, config, detector, hints_only=False):
    """A replay() session factory matching what the #208 fit trained and was scored with.

    Needs scripts/halo on the path. The model gets the fit's frozen system prompt, a turn on every audio
    segment with the automatic quotation marks, equivalent-match lookup and whole-verse Qur'an display.
    """
    from quotation_caption_session import QuranDisplayReviewSession
    from tolerant_lookup import formula_only, words
    from training.stock_retrieval_policy import EquivalentQuranDisplaySession

    base = EquivalentQuranDisplaySession if experiment.get("equivalent_lookup") else QuranDisplayReviewSession

    class DemoSession(base):
        segment = 0

        def _formula(self, start, end):
            return start is not None and end is not None and formula_only(words(" ".join(self.words[start:end])))

        def _render(self, drafts=()):
            # Stock phrases of any sermon (the shahada, the basmala, blessings on the Prophet) also occur inside
            # verses. Holding them as possible scripture blocks their translation, so they are released here.
            marks, receipts = self.marks, self.receipts
            # With hints_only the automatic marks stay in the prompt, where they prompt lookups, but hold nothing.
            self.marks = [] if hints_only else [row for row in marks if not self._formula(row["start"], row["end"])]
            self.receipts = [
                row for row in receipts
                if not (row["result"].get("status") in ("held", "unresolved")
                        and (row["result"].get("reason") == "formula_only"
                             or self._formula(row.get("hint_start", row.get("start")), row.get("hint_end", row.get("end")))))
            ]
            try:
                return super()._render(drafts)
            finally:
                self.marks, self.receipts = marks, receipts

        def advance(self, words, *, block_sequence, allow_empty=False):
            before = len(self.messages)
            super().advance(words, block_sequence=block_sequence, allow_empty=allow_empty or not hints_only)
            if len(self.messages) > before:
                self.messages[-1]["content"] += (
                    f"\nAudio segment {self.segment}. Last available word ID {len(self.words) - 1}. "
                    "You may act on these heard words now.")
                self.segment += 1

    def make(index, *, clock_ms, prompt_suffix=""):
        session = DemoSession(index, config=config, arm="tools", clock_ms=clock_ms, quran_detector=detector)
        session.messages[0]["content"] = experiment["system_prompt"]
        return session

    return make


MOSTLY_RECITED = 0.85  # share of a caption's words inside verified source text at which the card replaces it
LOOKUP_MS = 1000  # allowance for the source lookup after a block is recognised; measured cost is milliseconds


TAIL_WORDS = 2  # source words left unheard at the end of a match that are shown with it
PARTIAL_HADITH_WORDS = 6  # fewest heard words that may identify a narration recited in part


def scripture_pass(words, heard_ms, marks, lookup, formula, minimum_words=4, source=None, wording=None, plain=None):
    """Find recited verses and narrations without the model: look up every automatic mark, verse by verse.

    `marks` are the harness's automatic quotation marks over `words`; `lookup(name, start, end)` is the session's
    own source lookup; `heard_ms(word_id)` is when the block holding that word was recognised. Only verified
    source text comes back, one row per source per recitation, and stock sermon formulas are skipped.

    A narration is rarely recited whole, so a hadith lookup may come back matched in part ("cited", or verified
    on its wording alone) with no text of its own. `source(kind, source_id)` then supplies the published Arabic
    and English of the whole narration, and `part` says which words of it were heard.
    """
    found, latest = {}, {}
    for mark in sorted(marks, key=lambda row: (row["start"], row["end"])):
        start, end, kind = mark["start"], mark["end"], mark["kind"]
        if end - start < minimum_words or formula(words[start:end]):
            continue
        result = lookup("lookup_" + kind, start, end)
        rows = result.get("occurrences", []) if result.get("status") == "verified_occurrences" else [result]
        for row in rows:
            status = row.get("status", "verified")
            if not row.get("source_id") or status != "verified" and not (kind == "hadith" and status == "cited"):
                continue
            if kind == "hadith" and (status == "cited" or row.get("verified_wording") or not row.get("english")):
                whole = source(kind, row["source_id"]) if source else None
                if not whole or not whole.get("arabic") or not whole.get("english"):
                    continue
                row = {**row, "arabic": whole["arabic"], "english": whole["english"]}
            first, last = row.get("start", start), row.get("end", end)
            if last - first < minimum_words or formula(words[first:last]):
                continue
            key = kind, row["source_id"]
            earlier = latest.get(key)  # this source's most recent row: a recitation continues the last one
            part = [row.get("source_start"), row.get("source_end"), row.get("source_length")]
            part = part if all(type(value) is int for value in part) else None
            if wording and plain and part:  # the next heard words, when they are the source's next words
                grown = stretch({"end": last, "part": part}, plain, wording({"kind": kind, "source": row["source_id"],
                                                                             "part": part}))
                last = grown["end"]
            # A match that stops a word or two short of the source's end («…أن يضيع من» without its last word,
            # which the recognizer or the speaker's variant changed) is shown to the end: a card that breaks off
            # mid-phrase helps nobody, and one more word of the source misleads nobody.
            if part and 0 < part[2] - part[1] <= TAIL_WORDS:
                part[1] = part[2]
            # A few matching words inside a long narration are often only a name («سعد بن معاذ في») or a common
            # opening («يا أيها الناس اتقوا الله»): that is not a quotation. A part that short counts only as more
            # of a narration already found here (a refrain).
            whole_source = bool(part) and last - first >= part[2]
            if kind == "hadith" and not earlier and not whole_source and last - first < PARTIAL_HADITH_WORDS:
                continue
            # The same recitation seen through another mark continues the source where the last one left it.
            # The same words matched at a far place in the source (a narration's refrain) are another row.
            apart = bool(earlier and part and earlier.get("part")
                         and (part[0] > earlier["part"][1] + 3 or part[1] < earlier["part"][0] - 3))
            if earlier and first <= earlier["end"] + 12 and not apart:
                earlier["start"], earlier["end"] = min(earlier["start"], first), max(earlier["end"], last)
                earlier["matched"].append([first, last])
                if part and earlier.get("part"):
                    earlier["part"][:2] = [min(earlier["part"][0], part[0]), max(earlier["part"][1], part[1])]
                continue
            latest[key] = found[key if not earlier else (*key, first, part and part[0])] = {
                "kind": kind, "source": row["source_id"], "start": first, "end": last,
                "arabic": row.get("arabic", ""), "english": row.get("english", ""), "part": part,
                "matched": [[first, last]],  # the heard words that matched, without what the speaker put between
            }
    rows = sorted(found.values(), key=lambda row: (row["start"], row["end"]))
    verses = [row for row in rows if row["kind"] == "quran"]
    # A narration that quotes a verse matches the same words: the verse wins, as it does in the caption harness.
    rows = [row for row in rows if row["kind"] == "quran"
            or not any(row["start"] < verse["end"] and verse["start"] < row["end"] for verse in verses)]
    # Two collections can carry the same words: one card, for the narration matched over more of them.
    kept = []
    for row in sorted(rows, key=lambda row: (row["start"] - row["end"], row["start"])):
        if row["kind"] == "quran" or not any(
                other["kind"] == "hadith" and row["start"] < other["end"] and other["start"] < row["end"] for other in kept):
            kept.append(row)
    rows = sorted(kept, key=lambda row: (row["start"], row["end"]))
    for row in rows:
        row["heard_ms"] = heard_ms(row["end"] - 1)
    return rows


def near(left, right):
    """True for the same word, or two words of four letters or more that differ in one letter (a recognizer slip)."""
    if left == right:
        return True
    if min(len(left), len(right)) < 4 or abs(len(left) - len(right)) > 1:
        return False
    if len(left) == len(right):
        return sum(a != b for a, b in zip(left, right)) == 1
    short, long = sorted((left, right), key=len)
    return any(long[:at] + long[at + 1:] == short for at in range(len(long)))


def stretch(row, heard, wording, limit=12):
    """Extend a partly recited source over the next heard words when they are its next words, slips allowed.

    A match stops at a word the recognizer got one letter wrong («رأيته» for «رعيته»). The heard word is the
    evidence: with no next heard word, or a different one, nothing is added.
    """
    part = row.get("part")
    for _ in range(limit):
        if not part or not wording or len(wording) != part[2] or part[1] >= part[2] or row["end"] >= len(heard):
            break
        if not near(heard[row["end"]], wording[part[1]]):
            break
        row["end"], part[1] = row["end"] + 1, part[1] + 1
    return row


def one_recitation(rows, heard, source_words, gap=40, share=0.6):
    """Give one card to a narration that was matched piece by piece, in several collections or in one.

    A speaker recites one narration; one collection's wording matches its opening and another's matches a later
    clause, so the pass finds two sources side by side. When the words of both pieces are found, in order, in the
    wording of one of those sources, that source covers the recitation and gets the card. The first piece stays as
    it was shown, and the fuller card replaces it when its last words have been heard.

    The same holds for one source matched in pieces with the speaker's own words between them (a supplication
    recited with insertions): the card grows as the recitation goes on.

    `heard` holds the recognised words reduced to matching letters; `source_words(row)` is the source's wording
    in the same form. Rows come back in recited order.
    """
    rows = sorted(rows, key=lambda row: (row["start"], row["end"]))
    staged, at = [], 0
    while at + 1 < len(rows):
        left, right = rows[at], rows[at + 1]
        best = None
        onward = (left["source"] != right["source"] or left.get("part") and right.get("part")
                  and right["part"][0] >= left["part"][1])  # the same narration only further on, not a refrain
        if left["kind"] == right["kind"] == "hadith" and onward and right["start"] - left["end"] <= gap:
            start, end = left["start"], max(left["end"], right["end"])
            for row in (left, right) if left["source"] != right["source"] else (right,):
                wording = list(source_words(row) or ())
                places = {}
                # «وكلكم مسؤول» and «ومسؤول» are the same word to this comparison: collections differ in such joins.
                bare = lambda word: word[1:] if len(word) > 3 and word[0] == "\u0648" else word
                for block in SequenceMatcher(None, list(map(bare, heard[start:end])), list(map(bare, wording)),
                                             autojunk=False).get_matching_blocks():
                    places.update({start + block.a + step: block.b + step for step in range(block.size)})
                held = [sum(word in places for word in range(piece["start"], piece["end"])) for piece in (left, right)]
                enough = all(count >= share * (piece["end"] - piece["start"])
                             for count, piece in zip(held, (left, right)))
                compact = places and max(places.values()) - min(places.values()) < 2 * (end - start) + 6
                if enough and compact and (best is None or len(places) > best[0]):
                    own = row.get("part") or [len(wording), 0]  # what the lookup itself matched stays in
                    best = len(places), row, [min(min(places.values()), own[0]),
                                              max(max(places.values()) + 1, own[1]), len(wording)]
        if best is None:
            at += 1
            continue
        _, row, part = best
        staged.append(left)  # shown until the fuller card arrives; the later piece would arrive with it
        rows[at:at + 2] = [{**row, "start": left["start"], "end": max(left["end"], right["end"]), "part": part,
                            "heard_ms": max(left["heard_ms"], right["heard_ms"]),
                            "matched": [span for piece in (left, right)
                                        for span in piece.get("matched") or [[piece["start"], piece["end"]]]],
                            "replaces": [[left["start"], left["end"]]]}]
    return sorted(staged + rows, key=lambda row: (row["start"], row["end"]))


def word_times(trace):
    """Map each word id to the video time (ms) by which its audio block had been recognised."""
    lag = {block["sequence"]: block.get("decode_s", 0) * 1000 for block in trace.get("decode_blocks", [])}
    times = {}
    for arrival in trace.get("arrivals", []):
        for block in arrival.get("processed", []):
            ready = block["source_end_ms"] + lag.get(block.get("sequence"), 0)
            for word in block.get("new_word_ids", []):
                times.setdefault(word, round(ready))
    return times


def spoken_arabic(arabic, part, matching, plain):
    """The stretch of the source's own Arabic that was recited, or None when the whole verse was (or it is unknown).

    `part` is [first, end, length] counted in `matching`, the source's words as the index spells them for matching.
    The printed text spells and splits words differently (one printed word can be two matching words, and pause
    signs stand between words), so the two are aligned letter by letter. `plain(word)` is a printed word reduced
    to matching letters, empty for a sign that is not a word.
    """
    if not part or not matching:
        return None
    first, end, length = part
    if len(matching) != length or not 0 <= first < end <= length or end - first == length:
        return None
    printed = arabic.split()
    letters = [(letter, at) for at, word in enumerate(printed) for letter in plain(word)]
    wanted = [(letter, at) for at, word in enumerate(matching) for letter in word]
    blocks = SequenceMatcher(None, [letter for letter, _ in wanted], [letter for letter, _ in letters],
                             autojunk=False).get_matching_blocks()
    places = {}  # matching word -> printed words holding its matched letters
    for block in blocks:
        for step in range(block.size):
            places.setdefault(wanted[block.a + step][1], []).append(letters[block.b + step][1])
    inside = [place for word in range(first, end) for place in places.get(word, [])]
    if first not in places or end - 1 not in places or len({w for w in range(first, end) if w in places}) < 0.8 * (end - first):
        return None
    return " ".join(printed[min(places[first]):max(places[end - 1]) + 1]) if inside else None


ROMANIZED = set("\u0101\u012b\u016b\u1e25\u1e63\u1e0d\u1e6d\u1e93\u02bf\u02be\u0100\u1e24\u1e62")


def english_only(english):
    """A published translation without the romanized Arabic some editions print after it in brackets."""
    def keep(found):
        return "" if sum(letter in ROMANIZED for letter in found.group(0)) >= 3 else found.group(0)

    return re.sub(r"\s{2,}", " ", re.sub(r"\([^()]*(?:\)|$)", keep, english)).strip()


def pieces(english):
    """Cut a published translation at its own punctuation into pieces to choose from; every word is the publisher's."""
    english = english_only(english)
    out = []
    for piece in re.findall(r"[^,;:.!?\u2014]+[,;:.!?\u2014\"'\u201d\u2019)\]]*\s*", english) or [english]:
        if out and len(out[-1].split()) < 3:
            out[-1] += piece
        else:
            out.append(piece)
    if len(out) > 1 and len(out[-1].split()) < 3:
        out[-2:] = [out[-2] + out[-1]]
    return [piece.strip() for piece in out]


EXCERPT_PROMPT = (
    "A speaker recited part of a Qur'an verse or hadith. You are given the whole Arabic text, the part that was "
    "recited, and the published English translation cut into numbered pieces. Reply with only the numbers of the "
    "first and last piece that translate the recited part, in the form 3-4. Write no translation and no other text."
)


def excerpt_payload(arabic, recited, english, model="besmellm", hosted=False):
    numbered = "\n".join(f"[{number}] {piece}" for number, piece in enumerate(pieces(english), 1))
    body = {"model": model, "temperature": 0, "max_tokens": 200, "seed": 20261208, "messages": [
        {"role": "system", "content": EXCERPT_PROMPT},
        {"role": "user", "content": f"Whole Arabic text:\n{arabic}\n\nRecited part:\n{recited}\n\nPublished English:\n{numbered}"}]}
    # The hosted model reasons before it answers; with too few tokens the answer itself comes back empty.
    body.update({"reasoning_effort": "low", "max_tokens": 1500} if hosted
                else {"chat_template_kwargs": {"enable_thinking": False}})
    return body


def too_much(arabic, recited, english, chosen, part=None):
    """True when the English chosen is out of proportion to what was recited: it would run past the speech.

    The published English of half a narration is about half its translation. The share is counted from where
    the recitation starts (`part`, when known), because what precedes it is mostly the chain of narrators, long
    in Arabic and short in English. The slack is generous: a clause too many costs the listener nothing, while
    a card without English costs them the meaning. This only stops a few words from bringing a whole page.
    """
    said = len(recited.split()) / max(1, len(arabic.split()))
    if part and part[2] > part[0]:
        said = (part[1] - part[0]) / (part[2] - part[0])
    return len(chosen.split()) > (2 * said + 0.25) * max(1, len(english_only(english).split()))


def fitted(arabic, recited, english, reply, part=None):
    """The published English for a recited part: the model's choice, cut back until it is in proportion.

    The model points to where the recited words start in the translation. When its range runs far past them,
    pieces come off the end until the length fits the share recited. Empty when the reply is no valid choice or
    even its first piece is too much.
    """
    found = re.fullmatch(r"\s*\[?(\d+)\]?(?:\s*[-\u2013]\s*\[?(\d+)\]?)?\s*\.?\s*", reply or "")
    cut = pieces(english)
    if not found:
        return ""
    first, last = int(found.group(1)), int(found.group(2) or found.group(1))
    if not 1 <= first <= last <= len(cut):
        return ""
    while last >= first:
        chosen = " ".join(cut[first - 1:last])
        if not too_much(arabic, recited, english, chosen, part):
            return chosen
        last -= 1
    return ""


def excerpt(english, reply):
    """The published pieces the model chose, joined, or None when its reply is not a valid choice.

    Only the publisher's words can come out of this: the reply contributes two numbers and nothing else.
    """
    found = re.fullmatch(r"\s*\[?(\d+)\]?(?:\s*[-\u2013]\s*\[?(\d+)\]?)?\s*\.?\s*", reply or "")
    if not found:
        return None
    cut = pieces(english)
    first, last = int(found.group(1)), int(found.group(2) or found.group(1))
    return " ".join(cut[first - 1:last]) if 1 <= first <= last <= len(cut) else None
