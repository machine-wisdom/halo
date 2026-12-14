"""Check that a freshly loaded Qwen adapter still performs its demonstrated tool actions (#163).

Each saved example holds one exact chat request (messages, tool schema and decoding settings) and the tool action
that a post-trained checkpoint produced while stock did not. ``qualify`` records that contrast once on the serving
stack. ``verify`` replays the qualified examples against the adapter that was just loaded and checks the tool name and
the listed arguments only, so equivalent caption phrasing still passes. With no qualified examples the result is
``unverified``. The zero-delta and two-loader diagnostics stay reserved for investigating a failure.
"""

import argparse
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import sys
import urllib.request


ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
# Decoding is pinned per example; these defaults, matching the caption client, fill keys the example leaves out.
DEFAULT_DECODING = {"tool_choice": "auto", "temperature": 0, "seed": 20261208, "max_tokens": 1024,
                    "chat_template_kwargs": {"enable_thinking": False}}
REQUEST_KEYS = {"messages", "tools"}


class RejectRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def chat(url, model, example, timeout=240):
    body = {**DEFAULT_DECODING, **example.get("decoding", {}), **example["request"], "model": model}
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), RejectRedirects())
    with opener.open(req, timeout=timeout) as response:
        return json.load(response)


USABLE_FINISH = {"stop", "tool_calls"}


def observed_actions(response, model=None):
    """Tool calls the caption client would accept, as ``{"name", "arguments"}``.

    Mirrors ``matched_dar_runtime.QwenTranslator``: the reply must come from the requested alias, carry exactly one
    choice and finish with ``stop`` or ``tool_calls``. Anything else is recorded as unusable with no actions, so it
    can neither pass verification nor qualify. Unparseable arguments stay as raw text.
    """
    if not isinstance(response, dict) or not isinstance(response.get("choices"), list):
        return {"tool_calls": [], "content": None, "unusable": "malformed response"}
    choices = response["choices"]
    if model is not None and response.get("model") != model:
        return {"tool_calls": [], "content": None, "unusable": f"unexpected model alias {response.get('model')!r}"}
    if len(choices) != 1:
        return {"tool_calls": [], "content": None, "unusable": f"{len(choices)} choices"}
    choice = choices[0]
    message = choice.get("message") if isinstance(choice, dict) else None
    if not isinstance(message, dict) or not isinstance(message.get("tool_calls") or [], list):
        return {"tool_calls": [], "content": None, "unusable": "malformed choice or message"}
    if choice.get("finish_reason") not in USABLE_FINISH:
        return {"tool_calls": [], "content": None, "unusable": f"finish_reason {choice.get('finish_reason')!r}",
                "discarded_tool_calls": message.get("tool_calls") or []}
    actions = []
    for call in message.get("tool_calls") or []:
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict):
            return {"tool_calls": [], "content": None, "unusable": "malformed tool call"}
        raw = function.get("arguments")
        try:
            arguments = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            arguments = raw
        actions.append({"name": function.get("name"), "arguments": arguments})
    return {"tool_calls": actions, "content": message.get("content")}


def matches(expected, observed):
    """True when some call has the expected tool name and every expected argument value.

    Arguments the example does not list, such as commentary text, are not compared.
    """
    wanted = expected.get("arguments", {})
    return any(
        call["name"] == expected["name"] and isinstance(call["arguments"], dict)
        and all(key in call["arguments"] and call["arguments"][key] == value for key, value in wanted.items())
        for call in observed["tool_calls"]
    )


def checkpoint_identity(adapter_dir):
    path = Path(adapter_dir)
    identity = {"path": str(path)}
    for name in ADAPTER_FILES:
        with (path / name).open("rb") as stream:
            identity[name] = file_digest(stream, "sha256").hexdigest()
    receipt = path / "receipt.json"
    if receipt.exists():
        identity["receipt_step"] = json.loads(receipt.read_text()).get("step")
    return identity


def validate(example):
    if (not isinstance(example.get("id"), str) or not isinstance(example.get("request"), dict)
            or set(example["request"]) - REQUEST_KEYS or "messages" not in example["request"]
            or not isinstance(example.get("expected"), dict) or not isinstance(example["expected"].get("name"), str)
            or not isinstance(example["expected"].get("arguments", {}), dict)):
        raise ValueError(f"Malformed tool-use example: {example.get('id')!r}")
    return example


def read_examples(path, expected_sha256=None):
    if not path:
        if expected_sha256 is not None:
            raise ValueError("Supply the pinned tool-use example file")
        return [], None
    raw = Path(path).read_bytes()
    digest = sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Tool-use example file differs from its pinned SHA-256")
    data = json.loads(raw)
    if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
        raise ValueError("Expected a list of tool-use examples")
    examples = [validate(row) for row in data]
    ids = [row["id"] for row in examples]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate tool-use example IDs")
    return examples, digest


def load_examples(path):
    return read_examples(path)[0]


def observe(url, model, example, send):
    """One replay; a request error is recorded as an unusable observation instead of aborting the report."""
    try:
        return observed_actions(send(url, model, example), model)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        return {"tool_calls": [], "content": None, "unusable": f"request error {type(error).__name__}: {error}"}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def verify(url, model, examples, checkpoint, send=chat):
    qualified = [row for row in examples if row.get("qualification", {}).get("qualified") is True]
    records = []
    for example in qualified:
        observed = observe(url, model, example, send)
        records.append({
            "checkpoint": checkpoint, "example_id": example["id"], "expected": example["expected"],
            "observed": observed, "passed": matches(example["expected"], observed),
        })
    status = "unverified" if not records else "pass" if all(row["passed"] for row in records) else "fail"
    return {"status": status, "checked_at": now(), "model": model, "checkpoint": checkpoint,
            "qualified_examples": len(qualified), "skipped_unqualified": len(examples) - len(qualified),
            "failed": [row["example_id"] for row in records if not row["passed"]], "records": records}


def qualify(url, stock_model, model, candidates, checkpoint, send=chat):
    """Keep a candidate only where the checkpoint performs the expected action and stock does not."""
    results = []
    for example in candidates:
        stock = observe(url, stock_model, example, send)
        trained = observe(url, model, example, send)
        stock_hit, trained_hit = matches(example["expected"], stock), matches(example["expected"], trained)
        results.append({**example, "qualification": {
            # An unusable stock reply is not evidence that stock misses the action.
            "qualified": trained_hit and not stock_hit and "unusable" not in stock, "qualified_at": now(),
            "stock_model": stock_model, "model": model, "checkpoint": checkpoint,
            "decoding": {**DEFAULT_DECODING, **example.get("decoding", {})},
            "stock_observed": stock, "checkpoint_observed": trained,
            "stock_matched": stock_hit, "checkpoint_matched": trained_hit,
        }})
    return results


def request_tool_names(example):
    tools = example["request"].get("tools")
    if not isinstance(tools, list):
        return set()
    names = set()
    for tool in tools:
        function = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(function, dict) and isinstance(name := function.get("name"), str):
            names.add(name)
    return names


def log_summary(result, examples):
    """Operational summary for job logs: no model text or argument values, which can carry private sermon text."""
    allowed = {row["id"]: request_tool_names(row) for row in examples}
    return {
        "status": result["status"], "qualified_examples": result["qualified_examples"],
        "skipped_unqualified": result["skipped_unqualified"], "failed": result["failed"],
        "examples_sha256": result.get("examples_sha256"),
        "checkpoint": {key: value for key, value in result["checkpoint"].items() if key != "path"},
        "examples": [{
            "example_id": row["example_id"], "passed": row["passed"], "expected_tool": row["expected"]["name"],
            "observed_tools": [name for call in row["observed"]["tool_calls"]
                               if isinstance(name := call["name"], str) and name in allowed[row["example_id"]]],
            "unusable": "unusable" in row["observed"],
        } for row in result["records"]],
    }


def write_private(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def record_replay(url, model, adapter, batch, output):
    examples, examples_sha256 = batch
    result = verify(url, model, examples, checkpoint_identity(adapter))
    result["examples_sha256"] = examples_sha256
    write_private(output, result)
    print("CAPTION_ADAPTER_TOOL_CHECK", json.dumps(log_summary(result, examples)), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("verify", "qualify"):
        command = commands.add_parser(name)
        command.add_argument("--url", default="http://127.0.0.1:8000")
        command.add_argument("--model", required=True, help="Served alias of the loaded adapter")
        command.add_argument("--adapter-dir", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    commands.choices["verify"].add_argument("--examples", type=Path, help="Saved examples; omit for unverified")
    commands.choices["verify"].add_argument("--examples-sha256", help="Verify these exact saved example bytes")
    commands.choices["qualify"].add_argument("--stock-model", required=True)
    commands.choices["qualify"].add_argument("--candidates", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "qualify":
        results = qualify(args.url, args.stock_model, args.model, load_examples(args.candidates),
                          checkpoint_identity(args.adapter_dir))
        write_private(args.output, results)
        kept = sum(row["qualification"]["qualified"] for row in results)
        print("CAPTION_ADAPTER_TOOL_QUALIFY", json.dumps({"candidates": len(results), "qualified": kept}), flush=True)
        return 0
    batch = read_examples(args.examples, args.examples_sha256)
    result = record_replay(args.url, args.model, args.adapter_dir, batch, args.output)
    return 1 if result["status"] == "fail" else 0


if __name__ == "__main__":
    sys.exit(main())
