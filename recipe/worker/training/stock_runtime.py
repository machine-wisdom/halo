"""Adapt timed Nano records to the receipt-only stock policy."""

from quran_prefix_display import EXACT_QURAN_DISPLAY_POLICY, QuranDisplay
from training.streaming_inputs import timed_episode


def segment_clock(record):
    """Check the stock driver receives all original segments and no later words."""
    _, updates, _ = timed_episode(record, record["prompt"])
    segments = record["sweep_segments"]
    origin = record["provenance"]["source_start_ms"]
    end = record["provenance"]["source_end_ms"]
    schedule = record["decode_schedule"]
    by_sequence = {i: words for i, _, words in updates}
    if len(segments) != len(schedule) - 1 or not segments:
        raise ValueError("Stock policy must see all original audio segments, including empty word updates")
    ready, words, edge = 0, (), origin
    for sequence, (segment, (arrival, decode)) in enumerate(zip(segments, schedule[:-1], strict=True)):
        ready = round(max(ready, arrival) + decode, 6)
        words = by_sequence.get(sequence, words)
        start, stop = segment["start_ms"], segment["end_ms"]
        if (segment["sequence"] != sequence or type(start) is not int or type(stop) is not int
                or start != edge or stop <= start or stop > end or arrival < stop - origin
                or segment["word_end"] != len(words) or segment["available_at_ms"] != ready):
            raise ValueError("Stock segment does not match the assigned original clock and Nano prefix")
        edge = stop
    return segments


def meaning_episode(record):
    """Expose only the native clock and the independent commentary/by-meaning labels."""
    keys = ("id", "source", "split", "source_index_sha256", "provenance", "prompt", "arabic", "word_updates",
            "input_end_at_ms", "end_block_sequence", "decode_schedule", "sweep_segments",
            "word_times_ms", "commentary", "addition_checks")
    episode = {key: record[key] for key in keys if key in record}
    episode["quotes"] = [row for row in record.get("quotes", ()) if row.get("kind") == "hadith_by_meaning"]
    return episode


def stock_driver(record, index, config, experiment):
    from training.stock_retrieval_policy import StockDisplayEpisodeDriver

    episode = meaning_episode(record)
    exact_only = experiment.get('quran_display_policy') == EXACT_QURAN_DISPLAY_POLICY
    display = QuranDisplay(index, confidence=None) if exact_only else None
    if 'quran_fuzzy' in experiment:
        config = {**config, 'quran_fuzzy': experiment['quran_fuzzy']}
    return StockDisplayEpisodeDriver(episode, index, config, experiment, scripture_display=display)


def grade_stock(driver, references, score_pairs, *, trace=False):
    """No sweep, verbatim teacher labels, or unobserved occurrence denominator."""
    grade = driver.score(references, score_pairs, trace=trace)
    raw = grade["reward"]
    return {**grade, "normalized": 0.5 + 0.49 * raw / (8 + abs(raw)),
            "unsafe_total": grade["scripture"]["counts"]["unsafe_displays"]}
