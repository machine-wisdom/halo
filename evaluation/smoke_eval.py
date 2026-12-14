"""Local CPU protocol test. All model outputs are synthetic."""
from argparse import Namespace
from contextlib import redirect_stderr
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
from pathlib import Path
from threading import Thread
from unittest.mock import patch

import demo_replay
import legacy_coverage as evaluation

assets = Path(__file__).resolve().parents[1] / "data-release/private"
private = assets / "evaluation"
source = assets / "training/frozen/source/sources.sqlite"
requests_seen = set()


class Server(BaseHTTPRequestHandler):
    def do_POST(self):
        assert self.path == "/v1/chat/completions"
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        model = body["model"]
        seed = body["seed"]
        requests_seen.add(seed)
        assert body["temperature"] == 0 and body["chat_template_kwargs"] == {"enable_thinking": False}
        call = None
        if isinstance(body["tool_choice"], dict):
            call = {"name": "lookup_quran", "arguments": json.dumps({"first_word_id": 0, "last_word_id": 3})}
        else:
            assert body["max_tokens"] == 1024
            assert body["messages"][0]["role"] == "system"
            if model == "error":
                self.send_error(503)
                return
            if model == "caption-adapter" and len(body["messages"]) == 2:
                call = {"name": "emit_commentary", "arguments": json.dumps({
                    "first_word_id": 0, "last_word_id": 0, "text": "A mock final caption."
                })}
                if seed == 20261210:
                    call = {"name": "lookup_hadith", "arguments": json.dumps({"first_word_id": 0, "last_word_id": 3})}

        message = {"content": "WAIT"} if call is None else {"content": None, "tool_calls": [
            {"id": "mock-call", "type": "function", "function": call}
        ]}
        response = {"model": body["model"], "choices": [{
            "finish_reason": "stop" if call is None else "tool_calls", "message": message,
        }]}
        payload = json.dumps(response).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_):
        pass


for url in ("http://127.0.0.1:8000", "http://127.0.0.1:8000/v1/", "http://127.0.0.1:8000/v1/chat/completions"):
    assert evaluation.chat_endpoint(url) == "http://127.0.0.1:8000/v1/chat/completions"
try:
    evaluation.chat_endpoint("not-an-endpoint")
except ValueError:
    pass
else:
    raise AssertionError("An invalid server URL was accepted")

class SmokeServer(ThreadingHTTPServer):
    request_queue_size = 128


with SmokeServer(("127.0.0.1", 0), Server) as server:
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        server_url = f"http://127.0.0.1:{server.server_port}/v1"
        # The model and input clock are simulated for a fast CPU smoke test.
        with patch.object(demo_replay, "sleep", lambda _: None), patch.object(demo_replay, "monotonic", lambda: 0):
            for model, seed, numerator in [
                ("caption-stock", 20261208, 0),
                ("caption-adapter", 20261209, 375),
                ("caption-adapter", 20261210, 0),
            ]:
                args = Namespace(model=model, seed=seed, inputs=private, source_index=source, jobs=12, server_url=server_url)
                with redirect_stderr(StringIO()):
                    result = evaluation.evaluate(args)
                assert result["passages_with_text"] == numerator, (model, result["passages_with_text"])
                assert len(result["per_passage_has_text"]) == result["scored_passages"] == 375
                assert result["replayed_passages"] == 423
                assert result["request_finishes"]["stop"] > 0
                print(model, seed, f'{numerator}/375', f'{sum(result["request_finishes"].values())} requests')
            try:
                evaluation.evaluate(Namespace(model="error", seed=20261208, inputs=private,
                                               source_index=source, jobs=1, server_url=server_url))
            except RuntimeError as error:
                assert "http_error" in str(error)
                print("HTTP 503 aborts evaluation")
            else:
                raise AssertionError("HTTP 503 incorrectly produced a score")
        assert requests_seen == {20261208, 20261209, 20261210}
    finally:
        server.shutdown()
