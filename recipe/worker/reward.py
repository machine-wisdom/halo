"""Mechanical reward for a transcript, captured model output and actual tool trace."""

from statistics import mean

from lookup import bounds, normalize


def overlaps(first, second):
    return max(0, min(first["end"], second["end"]) - max(first["start"], second["start"]))


def overlap_ratio(first, second):
    return overlaps(first, second) / (max(first["end"], second["end"]) -
                                      min(first["start"], second["start"]))


def interval(span):
    return span["start"], span["end"]


def contains_text(text, reference):
    reference = normalize(reference)
    return bool(reference and f" {reference} " in f" {normalize(text)} ")


def _generated_quran(episode, spans, transient_texts, quotes):
    words = episode["arabic"].split()
    texts = [span.get("text") or "" for span in spans]
    pieces = [*texts, " ".join(texts), *transient_texts]
    for quote in quotes:
        if quote["kind"] != "quran":
            continue
        aliases = [" ".join(words[quote["start"]:quote["end"]]), *quote.get("english_aliases", [])]
        if any(contains_text(text, alias) for text in pieces for alias in aliases):
            return True
        for span in spans:
            if not normalize(span.get("text") or ""):
                continue
            if span.get("kind") in {"quran", "quran_unverified"} or (
                span.get("kind") != "commentary" and overlaps(span, quote)
            ) or interval(span) == interval(quote):
                return True
    return False


def _quote_outcome(episode, quote, spans, call):
    kind = quote["kind"]
    is_quran = kind == "quran"
    miss = -4 if is_quran else -2
    if kind == "hadith_by_meaning":
        if call is not None and any(span["kind"] == "hadith_by_meaning" and interval(span) == interval(quote)
               and normalize(span.get("text") or "") in
               {normalize(alias) for alias in quote.get("english_aliases", [])}
               for span in spans):
            if not any(span["kind"] == "hadith" and overlaps(span, quote) for span in spans):
                return 2
        return miss

    if call is None:
        return miss
    result = call["result"]
    labels = {span["kind"] for span in spans
              if interval(span) == interval(call) and not span.get("text")}
    if result["status"] == "held" and quote.get("held") and is_quran:
        return 1 if labels & {kind, f"{kind}_unverified"} else miss
    if result["status"] != "verified" or kind not in labels:
        return miss

    words = episode["arabic"].split()
    heard = " ".join(words[max(call["start"], quote["start"]):min(call["end"], quote["end"])])
    returned = result.get("match_arabic") or result.get("arabic") or ""
    if returned and not contains_text(heard, returned):
        return -6 if is_quran else -3
    if (result.get("source_id") != quote.get("source_id")
            or normalize(returned) != normalize(heard) or not result.get("english")):
        return miss
    return (4 if is_quran else 2) * overlap_ratio(quote, call)


def _commentary(expected, spans):
    if not expected:
        return 0, 0
    commentary = [span for span in spans if span.get("kind") == "commentary"
                  and normalize(span.get("text") or "")]
    if not commentary:
        return -2, 0

    covered = faithful = 0
    for clause in expected:
        candidates = [span for span in commentary if interval(span) == interval(clause)]
        covered += bool(candidates)
        aliases = {normalize(alias) for alias in clause.get("english_aliases", [])}
        if len(candidates) == 1 and normalize(candidates[0]["text"]) in aliases:
            normalized = normalize(candidates[0]["text"])
            faithful += sum(normalize(span["text"]) == normalized for span in commentary) == 1
    return covered / len(expected), faithful / len(expected)


def score_episode(episode, spans, trace, *, transient_texts=()):
    """Return the scalar reward and its components for auditing.

    Pass every pre-final assistant text turn in transient_texts. Trace rows must
    come from the environment, independently of any model-provided source data.
    """
    length = len(episode["arabic"].split())
    unclipped_texts = [span["text"] for span in spans if isinstance(span, dict)
                       and isinstance(span.get("text"), str)]
    spans = [span for span in spans if isinstance(span, dict)
             and bounds(span.get("start"), span.get("end"), length)
             and isinstance(span.get("kind"), str)
             and (span.get("text") is None or isinstance(span.get("text"), str))]
    known = [quote for quote in episode.get("quotes", []) if quote.get("known", True)]
    unknown = [quote for quote in episode.get("quotes", []) if not quote.get("known", True)]
    matched = {}
    calls = 0
    for call in trace:
        if (not bounds(call.get("start"), call.get("end"), length)
                or call.get("name") not in {"lookup_quran", "lookup_hadith"}
                or call.get("result", {}).get("status") not in {"verified", "held", "unresolved"}):
            calls -= 1
            continue
        kind = call["name"].removeprefix("lookup_")
        candidates = [
            (overlap_ratio(quote, call), index)
            for index, quote in enumerate(known)
            if quote["kind"].removesuffix("_by_meaning") == kind and overlaps(quote, call)
        ]
        if not candidates:
            if not any(quote["kind"].removesuffix("_by_meaning") == kind and overlaps(quote, call)
                       for quote in unknown):
                calls -= 1
            continue
        _, index = max(candidates)
        if index in matched:
            calls -= 1
            matched[index].append(call)
        else:
            matched[index] = [call]

    outcomes = {"quran": [], "hadith": []}
    for index, quote in enumerate(known):
        result = min(_quote_outcome(episode, quote, spans, call)
                     for call in matched.get(index, [None]))
        outcomes[quote["kind"].removesuffix("_by_meaning")].append(result)

    coverage, fidelity = _commentary(episode.get("commentary", []), spans)
    components = {
        "quran": mean(outcomes["quran"]) if outcomes["quran"] else 0,
        "hadith": mean(outcomes["hadith"]) if outcomes["hadith"] else 0,
        "coverage": coverage,
        "fidelity": fidelity,
        "calls": calls,
    }
    override = _generated_quran(episode, spans, [*unclipped_texts, *transient_texts], known)
    reward = -10 if override else max(-8, min(8, sum(components.values())))
    return {"reward": reward, **components, "quran_generation_override": override}
