"""Check the expected vLLM context error and the historical caption hold."""
from functools import partial
from io import BytesIO
import json
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from unittest.mock import patch

import live
from meaning import has_final_commentary


def vllm_error(code, detail):
    payload = detail if isinstance(detail, bytes) else json.dumps({"error": detail}).encode()
    return HTTPError("http://127.0.0.1:8000/v1/chat/completions", code, "fixture", {}, BytesIO(payload))


def verify_transport(observed):
    send = live.transport("http://127.0.0.1:8000/v1/chat/completions")
    assert live.context_limit_response(json.dumps({"error": observed}).encode())
    cases = [
        (400, observed, live.ContextLimitError),
        (400, {**observed, "param": "tool_choice"}, RuntimeError),
        (400, {**observed, "message": "Malformed tool payload"}, RuntimeError),
        (400, b"non-JSON upstream error", RuntimeError),
        (503, observed, RuntimeError),
    ]
    failures = [(vllm_error(code, body), expected) for code, body, expected in cases]
    failures.extend(((URLError("offline"), RuntimeError), (TimeoutError("timeout"), RuntimeError)))
    for failure, expected in failures:
        with patch.object(live, "urlopen", side_effect=failure):
            try:
                send({})
            except Exception as error:
                assert type(error) is expected, (failure, type(error))
            else:
                raise AssertionError("A rejected generation must never produce a reply")


def verify_replay():
    row = {
        "episode_id": "synthetic",
        "recognizer": live.NANO[0],
        "revision": live.NANO[1],
        "rate": live.RATE,
        "block_ms": live.BLOCK_MS,
        "overlap_ms": live.OVERLAP_MS,
        "composite": False,
        "blocks": [
            {"sequence": number, "arrival_ms": arrival, "start_ms": start, "end_ms": end,
             "speech_boundary": boundary, "end_of_stream": eos,
             "local_decode_ms": 0, "words": [] if eos else ["كلمة"]}
            for number, (arrival, start, end, boundary, eos) in enumerate(
                live.schedule_fields(0, 13_000, False)
            )
        ],
    }
    model = "caption-adapter"
    count = 0

    def send(payload):
        nonlocal count
        assert payload["model"] == model and payload["temperature"] == 0
        function = None
        if isinstance(payload["tool_choice"], dict):
            function = {"name": "lookup_quran", "arguments": '{"first_word_id":0,"last_word_id":3}'}
        else:
            count += 1
            if count == 1:
                function = {"name": "emit_commentary", "arguments": (
                    '{"first_word_id":0,"last_word_id":0,"text":"Previously published caption."}'
                )}
            else:
                raise live.ContextLimitError("Rejected at the original context limit")
        call = {"id": "synthetic", "type": "function", "function": function}
        return {"model": model, "choices": [
            {"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [call]}}
        ]}

    with (
        patch.object(live, "sleep", lambda _: None),
        patch.object(live, "monotonic", lambda: 0),
        patch.object(live, "replay", partial(live.replay, clock=lambda: 0, sleep=lambda _: None)),
        patch.object(live, "transport", lambda _: send),
        patch.object(live, "open_replay_index", lambda _: (SimpleNamespace(digest="test"), "test")),
    ):
        events, metadata = live.generate({row["episode_id"]: row}, None,
                                         "http://127.0.0.1:8000", model, 20261209, 1)
    assert set(events) == {row["episode_id"]}
    assert has_final_commentary(events[row["episode_id"]])
    assert count > 1 and metadata["context_limit_hold_count"] == count - 1
    assert metadata["request_finishes"] == {"tool_calls": 1}
    print(f"{count - 1} context rejections recorded and original caption retained")


if __name__ == "__main__":
    observed_error = {
        "message": "This model's maximum context length is 16384 tokens. However, your prompt contains "
                   "at least 16385 input tokens, which exceeds this limit even without any output tokens. "
                   "Please reduce the length of the input prompt. (parameter=input_tokens, value=16385)",
        "type": "BadRequestError", "param": "input_tokens", "code": 400,
    }
    verify_transport(observed_error)
    verify_replay()
