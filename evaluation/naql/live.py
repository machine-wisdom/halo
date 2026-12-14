"""Replay the frozen timed ASR panel on a vLLM chat-completions endpoint."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from citations.prepare import QURAN_DISPLAY_WITHHELD, open_replay_index as open_public_replay_index


RUNTIME = Path(__file__).resolve().parent / "runtime"
sys.path.insert(0, str(RUNTIME))

from incremental_caption import PROMPT, action_tools
from rolling_caption import AudioBlock
from timed_replay import replay


NANO = ("CohereLabs/cohere-transcribe-2.0-nano", "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8")
RATE = 16_000
BLOCK_MS = 7000
OVERLAP_MS = 750
PROMPT_SHA256 = "762ccb1bb831f75eaeeaf02b12694c440c25883bd9495d9b84fe41800bf5a357"
HISTORICAL_INDEX_SHA256 = "5ccd2e8721d849356fd5aecc04f29040368a7487868c727ecdd6da7e3a110ea7"
FLUENT = (
    "\n\nThe transcript is word for word as spoken. Write the English a listener would read comfortably: leave out "
    "filler words, false starts and repetitions, and write complete sentences. Do not add, drop or soften any "
    "meaning, and never tidy Qur'an or hadith wording: those are looked up, not rewritten."
)


def chat_endpoint(base):
    url = urlsplit(base.rstrip("/"))
    if (
        url.scheme not in {"http", "https"} or not url.hostname
        or url.username is not None or url.query or url.fragment
    ):
        raise ValueError("VLLM_SERVER_URL must be an HTTP(S) base URL without credentials, a query or a fragment")
    path = url.path
    if path.endswith("/v1/chat/completions"):
        return url.geturl()
    if not path.endswith("/v1"):
        path += "/v1"
    return url._replace(path=path + "/chat/completions").geturl()



class ContextLimitError(OSError):
    """The frozen model window left no room for this caption turn."""


def context_limit_response(body):
    try:
        error = json.loads(body)["error"]
    except (ValueError, TypeError, KeyError):
        return False
    if not isinstance(error, dict):
        return False
    message = error.get("message")
    return (
        error.get("code") == 400
        and error.get("type") == "BadRequestError"
        and error.get("param") == "input_tokens"
        and isinstance(message, str)
        and message.startswith("This model's maximum context length is ")
        and "input tokens, which exceeds this limit even without any output tokens." in message
    )


def transport(endpoint):
    def send(payload):
        request = Request(
            endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=300) as response:
                return json.load(response)
        except HTTPError as error:
            try:
                with error:
                    body = error.read(16_384) if error.code == 400 else b""
            except OSError as read_error:
                raise RuntimeError("Could not read the vLLM error response") from read_error
            if context_limit_response(body):
                raise ContextLimitError("vLLM rejected the caption turn at its context limit") from error
            raise RuntimeError(f"vLLM returned HTTP {error.code}") from error
        except OSError as error:
            raise RuntimeError("The vLLM request failed in transport") from error

    return send


def parser_preflight(send, alias, tools, seed):
    response = send({
        "model": alias, "tools": tools,
        "tool_choice": {"type": "function", "function": {"name": "lookup_quran"}},
        "messages": [{"role": "user", "content": "Call lookup_quran with first_word_id 0 and last_word_id 3."}],
        "max_tokens": 128, "temperature": 0, "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    [call] = response["choices"][0]["message"]["tool_calls"]
    function = call["function"]
    if (response["model"], function["name"], json.loads(function["arguments"])) != (
        alias, "lookup_quran", {"first_word_id": 0, "last_word_id": 3},
    ):
        raise ValueError(f"Forced-tool parser preflight did not round-trip for {alias}")


def schedule_fields(origin, end, composite):
    cuts = list(range(origin, end, 30_000)) + [end] if composite else [origin, end]
    for left, right in zip(cuts, cuts[1:]):
        block_start = left
        for block_end in range(left + BLOCK_MS, right + BLOCK_MS, BLOCK_MS):
            finish = min(block_end, right)
            yield finish - origin, block_start, finish, finish == right, False
            if finish == right:
                break
            block_start = finish - OVERLAP_MS
    yield end - origin, end, end, False, True


def timed_schedule(row):
    if (row["recognizer"], row["revision"]) != NANO or (
        row["rate"], row["block_ms"], row["overlap_ms"]
    ) != (RATE, BLOCK_MS, OVERLAP_MS):
        raise ValueError("Frozen recognizer or block schedule differs from the original replay")
    blocks = row["blocks"]
    origin, end = blocks[0]["start_ms"], blocks[-1]["end_ms"]
    frozen = schedule_fields(origin, end, row["composite"])
    schedule = []
    for sequence, (saved, expected) in enumerate(zip(blocks, frozen, strict=True)):
        arrival, start, finish, boundary, eos = expected
        if saved["sequence"] != sequence or (
            saved["arrival_ms"], saved["start_ms"], saved["end_ms"],
            saved["speech_boundary"], saved["end_of_stream"],
        ) != expected:
            raise ValueError(f"Frozen section boundaries differ for {row['episode_id']}")
        # The saved-word decoder only needs a nonempty immutable block identity.
        marker = b"" if eos else sequence.to_bytes(4, "little")
        schedule.append((arrival, AudioBlock(sequence, start, finish, marker,
                                             speech_boundary=boundary, end_of_stream=eos)))
    return schedule


def replay_passage(index, row, send, model, tools, seed):
    schedule = timed_schedule(row)
    finishes = Counter()

    def decode(block):
        saved = row["blocks"][block.sequence]
        sleep(saved["local_decode_ms"] / 1000)
        return saved["words"]

    def translate(messages):
        try:
            reply = send({
                "model": model, "seed": seed, "temperature": 0, "max_tokens": 1024,
                "chat_template_kwargs": {"enable_thinking": False},
                "tools": tools, "tool_choice": "auto", "messages": messages,
            })
        except ContextLimitError:
            finishes["context_limit"] += 1
            raise
        if reply["model"] != model:
            raise ValueError("vLLM response did not bind the requested model alias")
        choice, = reply["choices"]
        finish = choice["finish_reason"]
        finishes[finish] += 1
        if finish == "length":
            return {"content": None}
        if finish not in {"stop", "tool_calls"}:
            raise ValueError(f"Unexpected vLLM request finish {finish!r}")
        message = choice["message"]
        return {key: message[key] for key in ("content", "tool_calls") if key in message}

    trace = replay(index, schedule, decode, translate, source_origin_ms=schedule[0][1].start_ms,
                   monotonic_origin=monotonic(), prompt_suffix=FLUENT)
    if not trace["complete"]:
        raise RuntimeError(f"Incomplete replay for {row['episode_id']}")
    withheld = sum(
        receipt["kind"] == "quran" and not receipt["cached"]
        and receipt["result"]["status"] == "held"
        and receipt["result"].get("reason") == QURAN_DISPLAY_WITHHELD
        for receipt in trace["receipts"]
    )
    return row["episode_id"], trace["events"], finishes, withheld


def open_replay_index(path):
    if path.is_dir():
        return open_public_replay_index(path), "public_guarded"

    from full_source_index import open_full_index

    return open_full_index(path, HISTORICAL_INDEX_SHA256), "historical_full"


def generate(timed, source_path, server_url, model, seed, jobs):
    if sha256((PROMPT + FLUENT).encode()).hexdigest() != PROMPT_SHA256:
        raise ValueError("The caption prompt differs from the frozen demo prompt")
    index, index_mode = open_replay_index(source_path)
    send = transport(chat_endpoint(server_url))
    tools = action_tools()
    parser_preflight(send, model, tools, seed)
    events = {}
    finishes = Counter()
    quran_display_withheld_count = 0
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(replay_passage, index, row, send, model, tools, seed) for row in timed.values()]
        try:
            for done, future in enumerate(as_completed(futures), 1):
                episode, emitted, counts, withheld = future.result()
                events[episode] = emitted
                finishes.update(counts)
                quran_display_withheld_count += withheld
                if done % 50 == 0 or done == len(timed):
                    print(f"Replayed {done}/{len(timed)} passages", file=sys.stderr, flush=True)
        finally:
            for future in futures:
                future.cancel()

    return events, {
        "concurrency": jobs,
        "request_finishes": {
            finish: count for finish, count in sorted(finishes.items()) if finish != "context_limit"
        },
        "context_limit_hold_count": finishes["context_limit"],
        "quran_display_withheld_count": quran_display_withheld_count,
        "source_index_sha256": index.digest,
        "source_index_mode": index_mode,
        "prompt_sha256": PROMPT_SHA256,
    }
