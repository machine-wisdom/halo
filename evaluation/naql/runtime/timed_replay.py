"""Pace frozen ASR blocks through the original caption runtime."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
from queue import Queue
from threading import Event
from time import monotonic, sleep as real_sleep
from urllib.error import HTTPError

from rolling_caption import RollingCaption


def replay(index, schedule, decoder, translator, *, source_origin_ms, monotonic_origin,
           clock=monotonic, sleep=real_sleep, historical=False, on_release=None,
           release_receipts=False, boundary_retry=False, prompt_suffix="", incremental_session=None,
           capture_requests=False):
    """Pace one arm against its monotonic input clock and return a private trace.

    Schedule entries are (relative arrival milliseconds, AudioBlock). A producer
    releases audio against the input clock even while the serial caption kernel
    is busy. Arrival and worker handling are recorded separately. With
    capture_requests, the private trace includes model messages and HTTP errors.
    """
    decode_blocks = []
    publications = []
    policy_turns = []

    def timed_decode(block):
        started = clock()
        words = list(decoder(block))
        decode_blocks.append({
            "sequence": block.sequence, "start_ms": block.start_ms, "end_ms": block.end_ms,
            "decode_s": round(clock() - started, 9),
        })
        return words

    def timed_translate(messages):
        started = clock()
        turn = {"messages": deepcopy(messages)} if capture_requests else {}
        try:
            return translator(messages)
        except HTTPError as error:
            with error:
                if capture_requests:
                    body = error.read(65_537)
                    turn["http_error"] = {"status": error.code, "body": body[:65_536].decode("utf-8", "replace")}
                    if len(body) > 65_536:
                        turn["http_error"]["truncated"] = True
            turn["status"] = "transport_error"
            raise
        except OSError:
            turn["status"] = "transport_error"
            raise
        finally:
            turn["elapsed_s"] = round(clock() - started, 9)
            policy_turns.append(turn)

    def publish(event):
        publications.append(event)
        if on_release is not None:
            on_release(deepcopy(event))

    engine = RollingCaption(
        index, timed_decode, timed_translate, source_origin_ms=source_origin_ms,
        monotonic_origin=monotonic_origin, clock=clock, incremental=not historical,
        on_release=publish, release_receipts=release_receipts, boundary_retry=boundary_retry,
        prompt_suffix=prompt_suffix, incremental_session=incremental_session,
    )
    arrivals = []
    ready = Queue()
    cancelled = Event()

    def release_audio():
        previous_arrival = 0
        try:
            for scheduled_at_ms, block in schedule:
                if type(scheduled_at_ms) is not int or scheduled_at_ms < previous_arrival:
                    raise ValueError("Scheduled arrivals must be nondecreasing integer milliseconds")
                if scheduled_at_ms < block.end_ms - source_origin_ms:
                    raise ValueError("Audio cannot arrive before its sampled source endpoint")
                previous_arrival = scheduled_at_ms
                wait = monotonic_origin + scheduled_at_ms / 1000 - clock()
                if wait > 0:
                    if sleep is real_sleep:
                        cancelled.wait(wait)
                    else:
                        sleep(wait)
                if cancelled.is_set():
                    break
                observed = round((clock() - monotonic_origin) * 1000, 6)
                ready.put((scheduled_at_ms, observed, block))
        finally:
            ready.put(None)

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="dar-input") as pool:
        producer = pool.submit(release_audio)
        try:
            for scheduled_at_ms, observed, block in iter(ready.get, None):
                handled = round((clock() - monotonic_origin) * 1000, 6)
                arrivals.append({
                    "sequence": block.sequence, "scheduled_at_ms": scheduled_at_ms,
                    "arrived_at_ms": observed, "handled_at_ms": handled,
                    **engine.submit(block),
                })
            producer.result()
        finally:
            cancelled.set()

    return {
        **({} if historical else {"messages": engine.messages}),
        "complete": engine.closed, "clock_origin_monotonic_s": monotonic_origin,
        "source_origin_ms": source_origin_ms, "source_index_sha256": index.digest,
        "arrivals": arrivals, "decode_blocks": decode_blocks, "policy_turns": policy_turns,
        "events": publications, "input_words": [asdict(word) for word in engine.words],
        "attempts": engine.attempts, "receipts": engine.receipts, "records": engine.records,
    }
